from typing import List, Dict, Any
import chromadb
from chromadb.utils import embedding_functions
from qdrant_client import QdrantClient, models
from aios.config.config_manager import config as global_config
import json
import numpy as np
from tqdm import tqdm
from collections import defaultdict

import uuid

from threading import Lock

import openai

import os

from pulp import (
    LpProblem,
    LpMinimize,
    LpVariable,
    lpSum,
    PULP_CBC_CMD,
    value
)

import litellm

import tempfile
import gdown

from litellm import token_counter

"""
Load balancing strategies. Each class represents a strategy which returns the
next endpoint that the router should use.

Each strategy must implement the following:
    __init__(self, llm_name: list[str])
    __call__(self)

The llm_name list contains all the endpoints that the router was initialized
with. It is the strategy's job to then calculate which endpoint should be
used whenever the strategy is called in __call__, and then return the name of
the specific LLM endpoint.
"""

class RouterStrategy:
    Sequential = "sequential"
    Smart = "smart"

class SequentialRouting:
    """
    SequentialRouting 类实现了一种用于平衡 LLM 请求负载的循环选择策略。
    它遍历一个选定的语言模型列表，并根据请求计数返回相应的索引。

    这种策略确保了多个模型按顺序被利用，将查询均匀地分布在所有可用的配置上。

    参数:
        llm_configs (List[Dict[str, Any]]): 一个 LLM 配置列表，其中每个字典都包含模型信息，例如名称、后端以及其他可选参数。

    示例:
    ```python
    configs = [
        {"name": "gpt-4o-mini", "backend": "openai"},
        {"name": "qwen2.5-7b", "backend": "ollama"}
    ]

    selected_llms = [
        {"name": "gpt-4o-mini"},
        {"name": "qwen2.5-7b"}
    ]

    strategy = SimpleStrategy(llm_configs=configs)
    model_idxs = strategy.get_model_idxs(selected_llms, n_queries=3)
    ```
    """
    def __init__(self, llm_configs: List[Dict[str, Any]]):
        # 存储传入的 LLM 配置列表，供后续方法使用
        self.llm_configs = llm_configs
        # 初始化一个内部索引，用于在循环选择中跟踪当前应选择的模型位置
        # 这个索引会随着每次请求而递增，并在达到列表长度时重置为 0，实现循环
        self.idx = 0 # internal index to track the current model in the round-robin selection.

    # def __call__(self):
    #     return self.get_model()

    def get_model_idxs(self, selected_llm_lists: List[List[Dict[str, Any]]], queries: List[List[Dict[str, Any]]]):
        """
        Selects model indices from the available LLM configurations using a round-robin strategy.
        使用轮询策略从可用的 LLM 配置中选择模型索引。
        # 注意：函数文档字符串中提到 "round-robin strategy"，但实际代码逻辑更像是为每个查询找到其指定 LLM 的索引，
        # 而不是严格的轮询。实际逻辑请参见下方注释。

        Args:
            selected_llm_lists (List[List[str]]): A list of selected LLM names from which models will be chosen.
                                            # 一个 LLM 名称列表的列表，每个子列表对应一个查询，包含该查询可能使用的 LLM 配置。
                                            # 实际传入的是 List[List[Dict[str, Any]]]，每个 Dict 包含 "name" 等信息
            queries (List[List[Dict[str, Any]]]): A list of queries to distribute among the selected models.
                                            # 查询列表，每个查询对应 selected_llm_lists 中的一个 LLM 列表。

        Returns:
            List[int]: A list of indices corresponding to the selected models in `self.llm_configs`.
                # 一个整数列表，对应 `self.llm_configs` 中选定模型的索引。

        """
        # current  = self.selected_llms[self.idx] # 注释掉的代码，可能用于其他策略
        # 初始化一个空列表，用于存储为每个查询找到的模型索引
        model_idxs = []

        # 从 self.llm_configs 中提取所有可用模型的名称，形成一个列表
        available_models = [llm.name for llm in self.llm_configs]

        # 获取查询的总数，这决定了需要分配多少个模型索引
        n_queries = len(queries)

        # 遍历每个查询及其对应的 LLM 选择列表
        for i in range(n_queries):
            # 获取当前查询 (queries[i]) 对应的 LLM 选择列表 (selected_llm_lists[i])
            selected_llm_list = selected_llm_lists[i]

            # 检查当前查询是否指定了 LLM 列表，如果列表为空或未指定，则默认选择索引 0 的模型
            if not selected_llm_list or len(selected_llm_list) == 0:
                model_idxs.append(0) # 添加默认索引 0
                continue # 跳过本次循环，处理下一个查询

            # 初始化模型索引为 -1，表示尚未找到匹配的模型
            model_idx = -1
            # 遍历当前查询指定的 LLM 列表
            for selected_llm in selected_llm_list:
                # 检查当前 LLM 的名称是否在系统可用的模型列表中
                if selected_llm["name"] in available_models:
                    # 如果找到，记录该模型在 available_models 中的索引
                    model_idx = available_models.index(selected_llm["name"])
                    # 找到第一个匹配项后即跳出内层循环
                    break

            # 将找到的模型索引（或未找到时的 -1）添加到结果列表中
            model_idxs.append(model_idx)

        # 返回为所有查询分配的模型索引列表
        return model_idxs


def get_cost_per_token(model_name: str) -> tuple[float, float]:
    """Fetch the latest *per‑token* input/output pricing from LiteLLM.

    This pulls the live `model_cost` map which LiteLLM refreshes from
    `api.litellm.ai`, so you always have current pricing information.
    If the model is unknown, graceful fall‑back to zero cost.
    """
    cost_map = litellm.model_cost  # Live dict {model: {input_cost_per_token, output_cost_per_token, ...}}
    info = cost_map.get(model_name, {})
    return info.get("input_cost_per_token", 0.0), info.get("output_cost_per_token", 0.0)

def get_token_lengths(queries: List[List[Dict[str, Any]]]):
    """
    Get the token lengths of a list of queries.
    """
    return [token_counter(model="gpt-4o-mini", messages=query) for query in queries]

def messages_to_query(messages: List[Dict[str, str]],
                     strategy: str = "last_user") -> str:
    """
    Convert OpenAI ChatCompletion-style messages into a single query string.
    strategy:
      - "last_user": last user message only
      - "concat_users": concat all user messages
      - "concat_all": concat role-labelled full history
      - "summarize": use GPT to summarize into a short query
    """
    if strategy == "last_user":
        for msg in reversed(messages):
            if msg["role"] == "user":
                return msg["content"].strip()
        return ""  # fallback

    if strategy == "concat_users":
        return "\n\n".join(m["content"].strip()
                           for m in messages if m["role"] == "user")

    if strategy == "concat_all":
        return "\n\n".join(f'{m["role"].upper()}: {m["content"].strip()}'
                           for m in messages)

    if strategy == "summarize":
        full_text = "\n\n".join(f'{m["role"]}: {m["content"]}'
                                for m in messages)
        rsp = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system",
                 "content": ("You are a helpful assistant that rewrites a "
                             "dialogue into a concise search query.")},
                {"role": "user", "content": full_text}
            ],
            max_tokens=32,
            temperature=0.2
        )
        return rsp.choices[0].message.content.strip()

    raise ValueError("unknown strategy")

class SmartRouting:
    """具备成本/性能感知的 LLM 路由器。

    相较于原始版本，有两个**关键升级**：
    1.  **自动引导本地 ChromaDB**：首次运行时，自动从 Google Drive 拉取
       预先准备好的 JSONL 语料库（使用 `gdown`）来启动本地 ChromaDB。
    2.  **实时定价**：不再使用硬编码的令牌价格——我们调用 LiteLLM
       来获取每个模型最新的 `input_cost_per_token` / `output_cost_per_token`
       价格信息，且仅在需要时获取。
    """

    # ---------------------------------------------------------------------
    # Construction helpers
    # ---------------------------------------------------------------------

    class QueryStore:
        """Simple wrapper around ChromaDB persistent collections."""

        def __init__(self,
                    model_name: str = "all-MiniLM-L6-v2",              # 嵌入模型名称，默认为 "all-MiniLM-L6-v2"
                    persist_directory: str = "llm_router",            # 持久化数据存储的目录，默认为 "llm_router"
                    bootstrap_url: str | None = None):               # 用于引导数据库的 URL（例如从 Google Drive 下载数据），可选
            # 从全局配置中获取存储配置，如果没有则返回空字典
            storage_cfg = global_config.get_storage_config() or {}
            # 确定使用的向量数据库后端，优先级：环境变量 -> 存储配置 -> 默认值 "chroma"
            backend = (os.environ.get("VECTOR_DB_BACKEND") or storage_cfg.get("vector_db_backend") or "chroma").lower()

            # 构建持久化根目录的完整路径（相对于当前文件）
            self._persist_root = os.path.join(os.path.dirname(__file__), persist_directory)
            # 创建持久化根目录，如果不存在则创建 (exist_ok=True 避免重复创建报错)
            os.makedirs(self._persist_root, exist_ok=True)

            # 保存选定的后端类型
            self.backend = backend
            if backend == "qdrant": # 如果后端是 Qdrant
                # 从配置或环境变量中获取 Qdrant 连接参数，默认连接到本地 localhost:6333
                host = storage_cfg.get("qdrant_host", os.environ.get("QDRANT_HOST", "localhost"))
                port = int(storage_cfg.get("qdrant_port", os.environ.get("QDRANT_PORT", 6333)))
                api_key = storage_cfg.get("qdrant_api_key", os.environ.get("QDRANT_API_KEY"))
                # 创建 QdrantClient 实例
                self.qdrant = QdrantClient(host=host, port=port, api_key=api_key)
                # 确定 Qdrant 中使用的嵌入模型名称
                self.model_name = storage_cfg.get("qdrant_model_name") or os.environ.get("QDRANT_EMBEDDING_MODEL", model_name)
                # 定义 Qdrant 集合名称
                self.collection_name = "historical_queries"
                # 确保 Qdrant 集合存在（如果不存在则创建）
                self._ensure_qdrant_collection()
                # 对于 Qdrant 后端，ChromaDB 相关属性设为 None
                self.client = None
                self.embedding_function = None
                self.collection = None
            else: # 如果后端不是 Qdrant（默认为 ChromaDB）
                # 创建 ChromaDB 的持久化客户端，数据存储在 self._persist_root
                self.client = chromadb.PersistentClient(path=self._persist_root)
                # 使用默认的嵌入函数（通常是 Sentence Transformers 的 all-MiniLM-L6-v2）
                self.embedding_function = embedding_functions.DefaultEmbeddingFunction()
                # 获取或创建名为 "historical_queries" 的集合
                self.collection = self._get_or_create_collection("historical_queries")
                # 对于 ChromaDB 后端，Qdrant 相关属性设为 None
                self.qdrant = None
                # 保存嵌入模型名称
                self.model_name = model_name
                # 定义集合名称
                self.collection_name = "historical_queries"

            # 如果提供了 bootstrap_url，并且数据库是空的，则从 URL 引导数据
            if bootstrap_url:
                if backend == "qdrant":
                    # 获取 Qdrant 集合中的记录数
                    count = self._qdrant_count()
                    # 如果记录数为 0，说明数据库为空，从 Google Drive 引导数据
                    if count == 0:
                        self._bootstrap_from_drive(bootstrap_url)
                else: # backend == chroma 或其他
                    # 检查 ChromaDB 集合是否为空
                    if self.collection and self.collection.count() == 0:
                        # 如果集合为空，从 Google Drive 引导数据
                        self._bootstrap_from_drive(bootstrap_url)

        def _get_or_create_collection(self, name: str):
            if self.backend == "qdrant":
                return None
            if self.client is None:
                return None
            try:
                return self.client.get_collection(name=name, embedding_function=self.embedding_function)
            except Exception:
                return self.client.create_collection(name=name, embedding_function=self.embedding_function)

        def _ensure_qdrant_collection(self):
            if not self.qdrant.collection_exists(self.collection_name):
                dim = self.qdrant.get_embedding_size(self.model_name)
                self.qdrant.create_collection(
                    self.collection_name,
                    vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                )

        def _qdrant_count(self) -> int:
            try:
                count = self.qdrant.count(self.collection_name).count
                return count
            except Exception:
                return 0

        def _bootstrap_from_drive(self, url_or_id: str):
            print("\n[SmartRouting] Bootstrapping ChromaDB from Google Drive…\n")

            with tempfile.TemporaryDirectory() as tmp:
                # NB: gdown accepts both share links and raw IDs.
                local_path = os.path.join(tmp, "bootstrap.json")

                gdown.download(url_or_id, local_path, quiet=False, fuzzy=True)

                # Expect JSONL with {"query": ..., "split": "train"|"val"|"test", ...}
                # split_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
                with open(local_path, "r") as f:
                    data = json.load(f)

                self.add_data(data)

                print("[SmartRouting] Bootstrap complete – collections populated.\n")

        def add_data(self, data: List[Dict[str, Any]]):
            if self.backend == "qdrant":
                queries, metadatas, ids = [], [], []
            else:
                collection = self.collection
                queries, metadatas, ids = [], [], []

            correct_count = total_count = 0

            for idx, item in enumerate(tqdm(data, desc="Ingesting historical queries")):
                query = item["query"]
                model_metadatas = item["outputs"]
                for model_metadata in model_metadatas:
                    model_metadata.pop("prediction", None)
                meta = {
                    "input_token_length": item["input_token_length"],
                    "models": json.dumps(model_metadatas),  # store raw list
                }
                for output in item["outputs"]:
                    total_count += 1
                    if output["correctness"]:
                        correct_count += 1
                queries.append(query)
                metadatas.append(meta)
                ids.append(f"{idx}")

            if self.backend == "qdrant":
                docs = [models.Document(text=q, model=self.model_name) for q in queries]
                if docs:
                    # Deterministic UUIDv5 ids; store original in payload
                    q_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, i)) for i in ids]
                    for i, meta in enumerate(metadatas):
                        meta["original_id"] = ids[i]
                    self.qdrant.upload_collection(
                        collection_name=self.collection_name,
                        vectors=docs,
                        ids=q_ids,
                        payload=metadatas,
                    )
            else:
                if queries and metadatas and ids:  # Only add if we have data
                    collection.add(documents=queries, metadatas=metadatas, ids=ids)
                    print(f"[SmartRouting]: {total_count} historical queries ingested.")

        def query_similar(self, query: str | List[str], n_results: int = 16):
            if self.backend == "qdrant":
                qtext = query if isinstance(query, str) else query[0]
                results = self.qdrant.query_points(
                    collection_name=self.collection_name,
                    query=models.Document(text=qtext, model=self.model_name),
                    limit=n_results,
                ).points
                return {
                    "ids": [[(r.payload or {}).get("original_id", str(r.id)) for r in results]],
                    "metadatas": [[(r.payload or {}) for r in results]],
                    "documents": [[""] * len(results)],
                }
            collection = self.collection
            return collection.query(query_texts=query if isinstance(query, list) else [query], n_results=n_results)

        def predict(self, query: str | List[str], model_configs: List[Dict[str, Any]], n_similar: int = 16):
            similar = self.query_similar(query, n_results=n_similar)
            perf_mat, len_mat = [], []
            for meta_group in similar["metadatas"]:
                model_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"total_len": 0, "cnt": 0, "correct": 0})
                for meta in meta_group:
                    for m in json.loads(meta["models"]):
                        s = model_stats[m["model_name"]]
                        s["total_len"] += m["output_token_length"]
                        s["cnt"] += 1
                        s["correct"] += int(m["correctness"])
                perf_row, len_row = [], []
                for cfg in model_configs:
                    stats = model_stats.get(cfg["name"], None)
                    if stats and stats["cnt"]:
                        perf_row.append(stats["correct"] / stats["cnt"])
                        len_row.append(stats["total_len"] / stats["cnt"])
                    else:
                        perf_row.append(0.0)
                        len_row.append(0.0)
                perf_mat.append(perf_row)
                len_mat.append(len_row)
            return np.array(perf_mat), np.array(len_mat)

    # ---------------------------------------------------------------------
    # SmartRouting main methods
    # ---------------------------------------------------------------------

    def __init__(self,
                llm_configs: List[Dict[str, Any]],      # LLM 配置列表，每个字典包含模型信息
                bootstrap_url: str ,                    # 用于引导查询存储的 URL（例如从 Google Drive 获取初始数据）
                performance_requirement: float = 0.7,   # 性能要求阈值，默认为 0.7 (70%)
                n_similar: int = 16,                    # 在查找相似查询时返回的最大相似项数量，默认为 16
                ):
        # 保存传入的 LLM 配置列表
        self.llm_configs = llm_configs
        # 从 LLM 配置中提取所有可用模型的名称，创建列表
        self.available_models = [llm.name for llm in llm_configs]
        # 保存用于引导的 URL
        self.bootstrap_url = bootstrap_url
        # 保存性能要求阈值
        self.performance_requirement = performance_requirement
        # 保存查找相似查询时返回的数量
        self.n_similar = n_similar
        # 创建一个线程锁，用于在多线程环境中保护共享资源
        self.lock = Lock()
        # 定义最大输出长度限制
        self.max_output_limit = 1024
        # 定义桶的数量（可能用于性能分析或分段统计）
        self.num_buckets = 10
        # 计算每个桶的大小，用于将输出长度分段
        self.bucket_size = self.max_output_limit / self.num_buckets

        # 初始化查询存储器（QueryStore），如果存储为空，则会根据 bootstrap_url 自动填充数据
        self.store = self.QueryStore(bootstrap_url=bootstrap_url)

        # 打印初始化完成的信息，显示当前设置的性能阈值
        print(f"[SmartRouting] Ready – performance threshold: {self.performance_requirement}\n")

    # .....................................................................
    # Local (per‑query) optimisation helper
    # .....................................................................

    def _select_model_single(self, model_cfgs: List[Dict[str, Any]], perf: np.ndarray, cost: np.ndarray) -> int | None:
        qualified = [i for i, p in enumerate(perf) if p >= self.performance_requirement]
        if qualified:
            # Pick cheapest among qualified
            return min(qualified, key=lambda i: cost[i])
        # Else, fallback – best performance overall
        return int(np.argmax(perf)) if len(perf) else 0

    # .....................................................................
    # Public API – batch selection
    # .....................................................................

    def get_model_idxs(self, selected_llm_lists: List[List[Dict[str, Any]]], queries: List[str]):
        if len(selected_llm_lists) != len(queries):
            raise ValueError("selected_llm_lists must have same length as queries")

        input_lens = get_token_lengths(queries)
        chosen_indices: list[int] = []

        converted_queries = [messages_to_query(query) for query in queries]

        for q, q_len, candidate_cfgs in zip(converted_queries, input_lens, selected_llm_lists):
            perf, out_len = self.store.predict(q, candidate_cfgs, n_similar=self.n_similar)
            perf, out_len = perf[0], out_len[0]  # unpack single query

            # Dynamic price lookup via LiteLLM
            cost_scores = []
            for cfg, pred_len in zip(candidate_cfgs, out_len):
                in_cost_pt, out_cost_pt = get_cost_per_token(cfg["name"])
                cost_scores.append(q_len * in_cost_pt + pred_len * out_cost_pt)
            cost_scores = np.array(cost_scores)

            sel_local_idx = self._select_model_single(candidate_cfgs, perf, cost_scores)
            if sel_local_idx is None:
                chosen_indices.append(0)  # safe fallback
                continue

            # Map back to global llm_configs index
            sel_name = candidate_cfgs[sel_local_idx]["name"]

            sel_idx = self.available_models.index(sel_name)
            chosen_indices.append(sel_idx)

        return chosen_indices

    # .....................................................................
    # Global optimisation (unchanged except for cost lookup)
    # .....................................................................

    def optimize_model_selection_global(self, perf_scores: np.ndarray, cost_scores: np.ndarray):
        n_queries, n_models = perf_scores.shape
        prob = LpProblem("LLM_Scheduling", LpMinimize)
        x = LpVariable.dicts("assign", ((i, j) for i in range(n_queries) for j in range(n_models)), cat="Binary")
        prob += lpSum(x[i, j] * cost_scores[i, j] for i in range(n_queries) for j in range(n_models))
        prob += lpSum(x[i, j] * perf_scores[i, j] for i in range(n_queries) for j in range(n_models)) >= self.performance_requirement * n_queries
        for i in range(n_queries):
            prob += lpSum(x[i, j] for j in range(n_models)) == 1
        prob.solve(PULP_CBC_CMD(msg=False))
        sol = np.zeros((n_queries, n_models))
        for i in range(n_queries):
            for j in range(n_models):
                sol[i, j] = value(x[i, j])
        return np.argmax(sol, axis=1)
