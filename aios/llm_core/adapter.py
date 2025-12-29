from aios.context.simple_context import SimpleContextManager
from aios.llm_core.routing import RouterStrategy, SequentialRouting, SmartRouting
from aios.llm_core.local import HfLocalBackend
from aios.utils.id_generator import generator_tool_call_id
from cerebrum.llm.apis import LLMQuery, LLMResponse
from litellm import completion
import json
from .utils import merge_messages_with_tools, merge_messages_with_response_format, slash_to_double_underscore, double_underscore_to_slash, decode_litellm_tool_calls, decode_hf_tool_calls
from typing import Dict, Optional, Any, List, Union
import time
import re
import os
from aios.config.config_manager import config
from dataclasses import dataclass
import logging
from typing import Any
import concurrent.futures
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import traceback
import litellm
from .utils import check_availability_for_selected_llm_lists

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

from openai import OpenAI, APIError, RateLimitError, AuthenticationError, BadRequestError, APITimeoutError, APIConnectionError

@dataclass
class LLMConfig:
    """
    Data class to hold LLM configuration parameters.
    
    Attributes:
        name (str): Name of the LLM model
        backend (str): Backend type for the LLM
        max_gpu_memory (Optional[str]): Maximum GPU memory allocation
        eval_device (Optional[str]): Device for model evaluation
        hostname (Optional[str]): Hostname for the LLM service
        api_key (Optional[str]): API key for the LLM
    
    Example:
        ```python
        config = LLMConfig(
            name="gpt-4o-mini",
            backend="openai",
        )
        ```
    """
    name: str
    backend: Optional[str] = None
    max_gpu_memory: Optional[str] = None
    eval_device: Optional[str] = None
    hostname: Optional[str] = None
    api_key: Optional[str] = None

class LLMAdapter:
    """
    The LLMAdapter class is an abstraction layer that represents the LLM router.
    This router allows load-balancing of multiple varying endpoints so that
    multiple requests can be handled at once.
    
    Example:
        ```python
        configs = [
            {
                "name": "gpt-4o-mini",
                "backend": "openai",
            }, # OpenAI
            {
                "name": "qwen2.5:7b",
                "backend": "ollama",
                "hostname": "http://localhost:11434"
            }, # Ollama
            {
                "name": "mistral-7b",
                "backend": "hflocal",
                "max_gpu_memory": "12GiB"
            } # Hugging Face Local
        ]
        adapter = LLMAdapter(
            llm_configs=configs,
            log_mode="console",
            use_context_manager=True
        )
        ```
    """

    def __init__(
        self,
        llm_configs: List[Dict[str, Any]],           # LLM 配置列表
        api_key: Optional[Union[str, List[str]]] = None, # LLM 服务的 API 密钥（可选单个或多个）
        log_mode: str = "console",                  # LLM 处理状态的日志记录模式
        use_context_manager: bool = False,          # 是否使用上下文管理器
        routing_strategy: Optional[RouterStrategy] = RouterStrategy.Sequential, # 请求路由策略
        #默认路由策略是sequential
    ):
        """
        初始化 LLMAdapter。

        Args:
            llm_configs: LLM 配置列表
            api_key: LLM 服务的 API 密钥（可选单个或多个）
            log_mode: LLM 处理状态的日志记录模式
            use_context_manager: 是否使用上下文管理器
            routing_strategy: 请求路由策略
        """
        # 存储日志模式
        self.log_mode = log_mode
        
        # 存储是否使用上下文管理器的标志
        self.use_context_manager = use_context_manager
        
        # 如果启用了上下文管理器，则创建 SimpleContextManager 实例；否则设为 None
        self.context_manager = SimpleContextManager() if use_context_manager else None
        
        # 存储 LLM 配置列表
        self.llm_configs = llm_configs
        
        # 初始化一个空列表，用于存放 LLM 实例
        self.llms = []
        
        # 设置 API 密钥（具体实现未在此处展示）
        self._setup_api_keys()
        
        # 根据配置初始化 LLM 实例（具体实现未在此处展示）
        self._initialize_llms()
        
        # 从全局配置中获取路由策略，如果配置中未指定，则默认使用 Sequential 策略
        routing_strategy = config.get_router_config().get("strategy", RouterStrategy.Sequential)
        
        # breakpoint() # 调试断点（在活动代码中通常被注释掉）
        
        # 根据确定的路由策略创建相应的路由器实例
        if routing_strategy == RouterStrategy.Sequential:
            # 创建一个 SequentialRouting 实例，并传入 LLM 配置
            self.router = SequentialRouting(
                llm_configs=self.llm_configs
            )
        elif routing_strategy == RouterStrategy.Smart:
            # 创建一个 SmartRouting 实例，并传入 LLM 配置和可选的引导 URL
            self.router = SmartRouting(
                llm_configs=self.llm_configs,
                bootstrap_url=config.get_router_config().get("bootstrap_url", None) # 从配置中获取引导 URL，如果未配置则默认为 None
            )
        else:
            # 如果获取到的策略不被支持，则抛出错误
            raise ValueError(f"无效的路由策略: {routing_strategy}")

    def _setup_api_keys(self) -> None: # 定义一个私有方法，用于设置 API 密钥，无返回值
        """
        从配置文件或环境变量中为不同的 LLM 提供商设置 API 密钥。

        该方法按以下顺序检查 API 密钥：
        1. 配置文件 (config.yaml)
        2. 环境变量 (如果配置文件中未找到)

        """
        # 定义一个字典，将提供商名称映射到其对应的环境变量名称
        api_providers = {
            "openai": "OPENAI_API_KEY",      # OpenAI 提供商对应的环境变量名
            "gemini": "GEMINI_API_KEY",      # Gemini 提供商对应的环境变量名
            "groq": "GROQ_API_KEY",          # Groq 提供商对应的环境变量名
            "anthropic": "ANTHROPIC_API_KEY", # Anthropic 提供商对应的环境变量名
            "huggingface": "HF_AUTH_TOKEN",  # HuggingFace 提供商对应的环境变量名
            "novita": "NOVITA_API_KEY",      # Novita 提供商对应的环境变量名
        }
        
        # 记录一条信息日志，标记 LLMAdapter 初始化开始
        logger.info("=== LLMAdapter Initialization ===")
        
        # 遍历字典中的每个提供商及其对应的环境变量名
        for provider, env_var in api_providers.items():
            # 记录一条信息日志，说明正在检查当前提供商的 API 密钥
            logger.info(f"\nChecking {provider} API key:")
            # 从配置对象 (config) 中尝试获取当前提供商的 API 密钥
            api_key = config.get_api_key(provider)
            
            # 如果成功获取到 API 密钥（api_key 不为 None 或空）
            if api_key:
                # 记录一条信息日志，说明在配置文件中找到了密钥
                logger.info(f"- Found in config.yaml, setting to environment")
                # 特殊处理 HuggingFace 提供商，因为它可能需要设置多个环境变量
                if provider == "huggingface":
                    # 从获取到的 api_key 字典中提取 'auth_token'，并将其值设置到 'HF_TOKEN' 环境变量中
                    os.environ["HF_TOKEN"] = api_key.get("auth_token")
                    # 从获取到的 api_key 字典中提取 'cache_dir'，并将其值设置到 'HF_HOME' 环境变量中
                    os.environ["HF_HOME"] = api_key.get("cache_dir")
                    # 以下两行被注释掉了，表示不设置 HUGGING_FACE_API_KEY 环境变量
                    # os.environ["HUGGING_FACE_API_KEY"] = api_key
                    # logger.info("- Also set HUGGING_FACE_API_KEY")
                # 对于其他提供商
                else:
                    # 将获取到的 API 密钥值设置到对应的环境变量中
                    os.environ[env_var] = api_key

                

    def _initialize_llms(self) -> None: # 定义一个私有方法，用于初始化 LLM 后端，无返回值
        """Initialize LLM backends based on configurations."""
        # 初始化一个空列表，用于存储成功初始化的 LLM 配置对象
        initialized_configs = []
        # 遍历 self.llm_configs 列表中的每一个原始配置字典
        for config_dict in self.llm_configs:
            try:
                # Validate config dict structure if necessary before creating LLMConfig
                # 创建一个 LLMConfig 对象，从当前配置字典中提取相应的值
                llm_config = LLMConfig(
                    name=config_dict.get("name"),          # 从字典获取名称，如果不存在则为 None
                    backend=config_dict.get("backend"),    # 从字典获取后端，如果不存在则为 None
                    max_gpu_memory=config_dict.get("max_gpu_memory"), # 从字典获取最大 GPU 内存，如果不存在则为 None
                    eval_device=config_dict.get("eval_device"), # 从字典获取评估设备，如果不存在则为 None
                    hostname=config_dict.get("hostname"),  # 从字典获取主机名，如果不存在则为 None
                    api_key=config_dict.get("api_key")     # 从字典获取 API 密钥，如果不存在则为 None
                )
                # 检查 LLM 配置是否包含必需的 'name' 和 'backend' 属性
                if not llm_config.name or not llm_config.backend:
                    # 如果缺少必需项，记录警告日志并跳过当前配置，继续处理下一个
                    logger.warning(f"Skipping incomplete LLM config: {config_dict}")
                    continue

                # 调用私有方法 _initialize_single_llm，尝试根据 llm_config 初始化单个 LLM 模型
                initialized_model = self._initialize_single_llm(llm_config)
                # 检查初始化是否成功（假设 _initialize_single_llm 返回模型对象或 None）
                if initialized_model:
                    # 如果成功，将初始化后的模型对象添加到 self.llms 列表中
                    self.llms.append(initialized_model)
                    # 将对应的 LLM 配置对象添加到 initialized_configs 列表中
                    initialized_configs.append(llm_config)
                    # 记录成功初始化的日志
                    logger.info(f"Successfully initialized LLM: {llm_config.name} ({llm_config.backend})")
                else:
                    # 如果 _initialize_single_llm 返回 None 或假值
                    # _initialize_single_llm 方法内部已经记录了错误日志，这里只需跳过，不添加到列表
                    pass

            # 捕获处理单个配置过程中可能发生的任何异常
            except Exception as e:
                # 记录错误日志，包括配置名称（如果存在）和异常信息
                logger.error(f"Failed to process LLM configuration {config_dict.get('name', 'UNKNOWN')}: {e}", exc_info=True)

        # 更新 self.llm_configs 属性，使其只包含那些成功初始化的配置对象
        self.llm_configs = initialized_configs
        
        # 创建一个列表，包含所有成功初始化的 LLM 的名称
        self.available_llm_names = [llm_config.name for llm_config in self.llm_configs]
        
        # 检查是否有任何 LLM 成功初始化
        if not self.llms:
            # 如果 self.llms 列表为空，记录错误日志，提示适配器可能无法工作
            logger.error("No LLMs were successfully initialized. LLMAdapter may not function.")
        else:
            # 如果有成功初始化的 LLM，记录成功总数的日志
            logger.info(f"Total successfully initialized LLMs: {len(self.llms)}")

    def _initialize_single_llm(self, config: LLMConfig) -> Optional[Union[str, HfLocalBackend, OpenAI]]:
        """
        根据其配置初始化单个 LLM。记录错误并在失败时返回 None。

        Args:
            config: LLM 的配置对象
            
        Returns:
            初始化的模型实例或标识符，如果初始化失败则返回 None。
        """
        try:
            # 使用 match-case 语句根据配置中的后端类型进行分支处理
            match config.backend:
                # 匹配 "huggingface" 或 "hflocal" 后端
                case "huggingface" | "hflocal": # 允许别名
                    # 检查 HF_TOKEN 环境变量是否已设置（虽然通常使用 HF_TOKEN，但这里检查 HF_TOKEN）
                    # 如果未设置，可能影响对私有模型的访问
                    if not os.getenv("HF_TOKEN"):
                        logger.warning(f"HF_TOKEN environment variable not set. May impact private model access for {config.name}")
                    # 尝试初始化 HfLocalBackend 对象
                    # 如果 HfLocalBackend 初始化可能抛出特定错误，可以在这里添加 try-except
                    return HfLocalBackend(
                        model_name=config.name,          # 传递模型名称
                        max_gpu_memory=config.max_gpu_memory, # 传递最大 GPU 内存限制
                        eval_device=config.eval_device   # 传递评估设备
                    )
                
                # 匹配 "vllm" 或 "sglang" 后端
                case "vllm" | "sglang":
                    # 这些后端使用与 OpenAI 兼容的端点，因此需要 hostname (base_url)
                    if not config.hostname:
                        # 如果 hostname 未提供，记录错误并返回 None
                        logger.error(f"Hostname (base_url) required for {config.backend} backend ({config.name}) but not provided.")
                        return None
                    # 初始化 OpenAI 客户端，如果 URL 格式错误可能会失败，但这种情况较少见
                    # 如果配置中提供了 api_key 则使用，否则使用占位符 "sk-placeholder"
                    return OpenAI(
                        base_url=config.hostname,        # 设置基础 URL
                        api_key=config.api_key or "sk-placeholder" # 使用配置提供的密钥或占位符
                    )
                    
                # 匹配其他所有未明确列出的后端（通常用于 LiteLLM 支持的后端）
                case _:
                    # 获取后端名称
                    backend_name = config.backend
                    # if backend_name == "google":
                    #     backend_name = "gemini" # LiteLLM 使用 'gemini' （此行被注释掉了）

                    # 为常见的 LiteLLM 后端检查必要的 API 密钥环境变量
                    key_var_map = {
                        "openai": "OPENAI_API_KEY",      # OpenAI 后端需要 OPENAI_API_KEY 环境变量
                        "gemini": "GEMINI_API_KEY",      # Gemini 后端需要 GEMINI_API_KEY 环境变量
                        "anthropic": "ANTHROPIC_API_KEY", # Anthropic 后端需要 ANTHROPIC_API_KEY 环境变量
                        "groq": "GROQ_API_KEY",          # Groq 后端需要 GROQ_API_KEY 环境变量
                        # 根据需要添加其他后端
                    }
                    # 检查当前后端是否在映射中，并且对应的环境变量是否未设置
                    if backend_name in key_var_map and not os.getenv(key_var_map[backend_name]):
                        # 如果配置中提供了 api_key，则将其设置为对应的环境变量作为后备方案
                        if config.api_key:
                            os.environ[key_var_map[backend_name]] = config.api_key
                            logger.info(f"Using API key from config for {backend_name}") # 记录信息日志
                        else:
                            # 如果环境变量未设置且配置中也没有 api_key，记录警告
                            logger.warning(f"Required API key environment variable '{key_var_map[backend_name]}' not set for {config.name} ({backend_name}).")
                            # 根据严格程度，你可以在这里返回 None，或者让 LiteLLM 稍后处理
                            # 目前让 LiteLLM 处理，如果需要它会在稍后抛出错误

                    # 为 LiteLLM 构造模型字符串
                    prefix = f"{backend_name}/" # 创建后端前缀
                    # 检查模型名称是否已经包含了正确的前缀
                    if config.name.startswith(prefix):
                        return config.name # 如果已包含前缀，直接返回
                    else:
                        return prefix + config.name # 否则添加前缀后返回

        # 捕获初始化过程中可能发生的任何异常
        except Exception as e:
            # 记录错误日志，包括模型名称、后端和错误信息
            logger.error(f"Error initializing LLM {config.name} ({config.backend}): {e}", exc_info=True)
            return None # 初始化失败，返回 None

    def _handle_completion_error(self, error: Exception, model_name: Optional[str] = "Unknown") -> LLMResponse:
        """
        Handle errors that occur during LLM completion, mapping them to LLMResponse.

        Args:
            error: The exception that occurred
            model_name: Name of the model that caused the error

        Returns:
            LLMResponse with appropriate error message and status code
        """
        error_msg = str(error)
        status_code = 500 # Default internal server error
        user_message = f"LLM Error with model '{model_name}': An unexpected error occurred."
        
        # --- Specific OpenAI/LiteLLM Error Handling ---
        # Note: LiteLLM often wraps underlying provider errors.
        if isinstance(error, AuthenticationError) or "invalid api key" in error_msg.lower() or "authentication" in error_msg.lower():
            status_code = 401 # Unauthorized
            user_message = f"Authentication Error with model '{model_name}': Invalid or missing API key."
            # Mask API key if present in the raw error message
            try:
                # Simple regex to find potential keys (sk-..., gsk_..., etc.)
                masked_error_msg = re.sub(r"([a-zA-Z0-9_]{2})[a-zA-Z0-9_.-]+([a-zA-Z0-9_]{4})", r"\1****\2", error_msg)
                error_msg = masked_error_msg
            except Exception:
                pass # Ignore masking errors
        elif isinstance(error, RateLimitError) or "rate limit" in error_msg.lower():
            status_code = 429 # Too Many Requests
            user_message = f"Rate Limit Exceeded for model '{model_name}'. Please try again later."
        elif isinstance(error, BadRequestError) or "bad request" in error_msg.lower() or "invalid parameter" in error_msg.lower() :
            status_code = 400 # Bad Request
            user_message = f"Invalid Request for model '{model_name}'. Check your input parameters (e.g., messages, tools format)."
        elif isinstance(error, APITimeoutError) or "timeout" in error_msg.lower():
            status_code = 408 # Request Timeout
            user_message = f"Request Timed Out for model '{model_name}'. The operation took too long."
        elif isinstance(error, APIConnectionError) or "connection error" in error_msg.lower():
            status_code = 503 # Service Unavailable
            user_message = f"Connection Error with model '{model_name}'. Could not reach the LLM service."
        elif isinstance(error, APIError): # General API error from provider
            status_code = 502 # Bad Gateway (if error seems provider-side)
            user_message = f"API Error from model '{model_name}'. The provider reported an issue."
        elif isinstance(error, litellm.exceptions.NotFound):
            status_code = 404 # Not Found
            user_message = f"Model Not Found: The specified model '{model_name}' could not be found or accessed."
        # --- Add more specific exception checks as needed ---
        logger.error(f"LLM completion error for model '{model_name}': {error_msg}", exc_info=True) # Log full traceback

        return LLMResponse(
            response_message=None,
            error=user_message,
            finished=True,
            status_code=status_code
        )
        
    def execute_llm_syscalls(
            self,
            llm_syscalls: List[LLMQuery],
        ) -> None:
            """
            使用配置的路由策略和并行执行来执行一批 LLM 系统调用。

            该函数负责协调整个 LLM 批量请求的处理流程，包括：
            1. 检查是否有可用的 LLM 后端。
            2. 验证每个请求指定的 LLM 是否可用。
            3. 根据路由策略为每个请求选择合适的模型索引。
            4. 将请求按选定的模型分组。
            5. 使用线程池并发地为每个模型组处理请求。
            6. 更新原始请求对象的状态和响应。

            参数:
                llm_syscalls: 一个 LLMQuery 对象的列表，代表待执行的 LLM 请求。

            返回:
                一个 LLMResponse 对象的列表，与输入的 syscall 一一对应。
                如果在分派 *之前* 发生错误，则其对应的响应将是一个错误 LLMResponse。
            """
            # 获取待处理的系统调用数量
            num_syscalls = len(llm_syscalls)
            # 如果批次为空，则直接返回空列表
            if num_syscalls == 0:
                return []

            # 记录批次开始执行的时间
            start_exec_time = time.time()
            logger.info(f"Starting batch execution for {num_syscalls} LLM syscalls...")
            
            # 检查是否存在任何已成功初始化的 LLM 实例
            if not self.llms:
                logger.error("Cannot execute syscalls: No LLMs were successfully initialized.")
                # 创建一个通用的错误响应
                error_response = LLMResponse(
                    response_message=None,
                    error="System Error: No LLM backends available.",
                    finished=True,
                    status_code=503 # Service Unavailable
                )
                # 为每个请求设置错误状态和响应
                for llm_syscall in llm_syscalls:
                    llm_syscall.set_status("done")
                    llm_syscall.set_response(error_response)
                    llm_syscall.set_end_time(time.time())
                    llm_syscall.event.set() # 通知等待者该请求已完成
                
                return             
            
            
            # 从每个系统调用对象中提取用户指定的 LLM 列表
            selected_llm_lists = [syscall.query.llms for syscall in llm_syscalls]
            
            # 如果某个请求没有指定特定的 LLM，则使用所有已配置的 LLM 作为备选
            for i, selected_llm_list in enumerate(selected_llm_lists):
                if not selected_llm_list:
                    selected_llm_lists[i] = [{"name": llm_config.name, "backend": llm_config.backend} for llm_config in self.llm_configs]
            
            # 检查每个请求指定的 LLM 列表中是否有至少一个当前可用
            selected_llm_lists_availability = check_availability_for_selected_llm_lists(self.available_llm_names, selected_llm_lists)
            
            # 存放可以继续执行的系统调用
            executable_llm_syscalls = []
            # 存放与可执行调用对应的、经过可用性检查的 LLM 列表
            available_selected_llm_lists = []
            
            # breakpoint()
            
            # 遍历可用性检查结果
            for i, selected_llm_list_availability in enumerate(selected_llm_lists_availability):
                # 如果指定的 LLM 都不可用，则为该请求设置错误状态和响应
                if not selected_llm_list_availability:
                    logger.error(f"Selected LLMs are not available for syscall at index {i}")
                    llm_syscall = llm_syscalls[i]
                    llm_syscall.set_status("done")
                    llm_syscall.set_response(LLMResponse(response_message=None, error="Selected LLMs are not all available. Please check the available LLMs.", finished=True, status_code=500))
                    llm_syscall.set_end_time(time.time())
                    llm_syscall.event.set()
                else:
                    # 如果指定的 LLM 可用，则将其加入可执行列表
                    executable_llm_syscalls.append(llm_syscalls[i])
                    available_selected_llm_lists.append(selected_llm_lists[i])
            
            # 从可执行的系统调用中提取消息内容，用于路由决策
            queries = [syscall.query.messages for syscall in executable_llm_syscalls]
            
            # 使用路由器根据消息和可用 LLM 列表为每个请求选择一个模型索引
            model_idxs = self.router.get_model_idxs(available_selected_llm_lists, queries)
            
            # 创建一个字典，用于将模型索引映射到该模型需要处理的系统调用列表（分组）
            grouped_tasks = defaultdict(list)

            # 遍历可执行的系统调用，根据其分配到的模型索引进行分组
            for i, llm_syscall in enumerate(executable_llm_syscalls):
                model_idx = model_idxs[i]
                
                # 将当前系统调用添加到其对应模型索引的列表中
                if model_idx not in grouped_tasks:
                    grouped_tasks[model_idx] = []
                grouped_tasks[model_idx].append(llm_syscall)
                
            # --- 3. 使用 ThreadPoolExecutor 进行并行执行 ---
            # 如果没有任何任务被成功分组（例如，所有路由都失败了）
            if not grouped_tasks:
                logger.warning("No tasks were grouped for execution.")
                # 为所有可执行的请求设置一个通用的路由错误
                error_response = LLMResponse(response_message=None, error="System Error: LLM routing failed.", finished=True, status_code=500)
                for llm_syscall in executable_llm_syscalls:
                    llm_syscall.set_status("done")
                    llm_syscall.set_response(error_response)
                    llm_syscall.set_end_time(time.time())
                    llm_syscall.event.set()
                return

            # 确定外层执行器的最大工作线程数（每个工作线程处理一个模型组）
            max_group_workers = len(grouped_tasks)
            logger.info(f"Processing {len(grouped_tasks)} model groups...")

            # 用于存储结果的字典，以原始索引为键
            results_dict = {}

            try:
                # 创建一个线程池执行器，为每个模型组分配一个工作线程
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_group_workers, thread_name_prefix="LLMGroupWorker") as group_executor:
                    # 提交任务到线程池，并将 Future 对象映射回其对应的模型索引
                    future_to_group = {
                        group_executor.submit(self._process_batch_for_model, model_idx, tasks): model_idx
                        for model_idx, tasks in grouped_tasks.items()
                    }

                    # 等待任意一个提交的任务完成
                    for future in concurrent.futures.as_completed(future_to_group):
                        # 获取完成任务对应的模型索引
                        model_idx_completed = future_to_group[future]
                        # 根据索引获取模型配置
                        model_config = self.llm_configs[model_idx_completed] # Get config using index
                        # 获取模型名称
                        model_name_completed = model_config.name

                        try:
                            # 获取工作线程的返回结果
                            # 结果是一个元组列表，每个元组包含 (原始索引, (syscall_object, LLMResponse))
                            group_results = future.result() # 如果工作线程内部出错，这里会抛出异常
                            
                            # 遍历工作线程返回的每个结果
                            for original_idx, (syscall_obj, response) in group_results:
                                # 将响应存入结果字典
                                results_dict[original_idx] = response # Store the LLMResponse
                                # 根据响应的 finished 状态更新系统调用对象的状态
                                if response.finished:
                                    syscall_obj.set_status("done")
                                else:
                                    # 此情况可能表示中断或流式处理，可根据需要调整
                                    syscall_obj.set_status("suspend") # Or another status?
                                # 设置响应对象
                                syscall_obj.set_response(response)
                                # 设置结束时间
                                syscall_obj.set_end_time(time.time())
                                # 设置事件，通知等待此特定 syscall 的线程
                                syscall_obj.event.set() # Notify anyone waiting on this specific syscall

                            logger.info(f"Group processing completed for model '{model_name_completed}' (Index {model_idx_completed}). Processed {len(group_results)} tasks.")

                        except Exception as exc:
                            # 捕获在 _process_batch_for_model 工作线程内部发生的异常
                            logger.error(f"Worker thread for model group '{model_name_completed}' (Index {model_idx_completed}) failed: {exc}", exc_info=True)
                            # 为所有分配给这个失败的工作线程的原始任务设置错误响应
                            error_response = LLMResponse(
                                response_message=None,
                                error=f"Worker exception: {exc}",
                                finished=True,
                                status_code=500
                            )
                            # 获取分配给失败组的任务列表
                            tasks_in_failed_group = grouped_tasks[model_idx_completed]
                            for failed_original_idx, failed_syscall in tasks_in_failed_group:
                                # 避免覆盖已经处理完成的任务
                                if failed_original_idx not in results_dict: # Avoid overwriting if processed before crash
                                    results_dict[failed_original_idx] = error_response
                                    failed_syscall.set_status("error")
                                    failed_syscall.set_response(error_response)
                                    failed_syscall.set_end_time(time.time())
                                    failed_syscall.event.set()


            except Exception as outer_exc:
                # 捕获线程池执行器设置或管理过程中发生的错误
                logger.error(f"Critical error during batch execution setup: {outer_exc}", exc_info=True)
                error_response = LLMResponse(
                    response_message=None,
                    error=str(outer_exc),
                    finished=True,
                    status_code=500
                )
                # 为所有尚未收到结果的可执行任务分配错误响应
                for llm_syscall in executable_llm_syscalls:
                    llm_syscall.set_status("error")
                    llm_syscall.set_response(error_response)
                    llm_syscall.set_end_time(time.time())
                    llm_syscall.event.set()

            # 记录批次执行结束时间并输出耗时日志
            end_exec_time = time.time()
            logger.info(f"Batch execution finished for {num_syscalls} syscalls in {end_exec_time - start_exec_time:.2f} seconds.")
            
            return

    
    def _process_batch_for_model(self, model_idx, tasks_with_indices):
        """
        Process a batch of tasks assigned to a specific model index using another ThreadPoolExecutor.
        # 使用另一个 ThreadPoolExecutor 处理分配给特定模型索引的一批任务。

        Args:
            model_idx: Index of the target model configuration.
                    # 目标模型配置的索引。
            tasks_with_indices: List of tuples: [(original_index, llm_syscall), ...]
                            # 包含元组的列表：[(原始索引, llm_syscall 对象), ...]

        Returns:
            List of tuples: [(original_index, (llm_syscall, LLMResponse)), ...]
                    # 元组列表：[(原始索引, (llm_syscall 对象, LLMResponse 对象)), ...]
            Raises exceptions if the inner execution fails critically.
            # 如果内部执行发生严重错误，则抛出异常。
        """
        # 根据模型索引获取模型配置
        model_config = self.llm_configs[model_idx]
        # 记录日志：开始处理该模型上的任务批次
        logger.info(f"Starting processing for {len(tasks_with_indices)} tasks on model '{model_config.name}' (Index {model_idx}).")
        
        # 初始化用于存储批次处理结果的列表
        batch_results = []
        # 设置内层线程池的最大工作线程数，等于该批次任务的数量，允许并行处理该模型上的所有任务
        max_workers = len(tasks_with_indices)

        try:
            # 创建一个内层的线程池执行器，专门用于处理这个模型上的任务批次
            # 线程名称前缀包含模型索引，便于调试
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=f"LLMWorker_M{model_idx}") as executor:
                # 创建一个字典，将 Future 对象映射回其在 tasks_with_indices 中的原始索引，以便关联结果
                future_to_original_index = {
                    # 提交单个任务到线程池执行
                    # 调用 self.execute_llm_syscall 方法处理单个请求
                    # executor.submit 返回一个 Future 对象
                    executor.submit(self.execute_llm_syscall, model_idx, llm_syscall): original_idx
                    # 遍历传入的任务列表，获取原始索引和 syscall 对象
                    for original_idx, llm_syscall in enumerate(tasks_with_indices)
                }

                # 使用 as_completed 等待线程池中的任务完成，无论完成顺序如何
                for future in concurrent.futures.as_completed(future_to_original_index):
                    # 通过 Future 对象获取其对应的原始索引
                    original_idx = future_to_original_index[future]
                    # 根据原始索引获取对应的 syscall 对象（注意：这里 tasks_with_indices 是 (idx, syscall) 的列表，enumerate 又给它加了一层索引）
                    # 实际上，tasks_with_indices[original_idx] 是 (original_idx_in_outer_scope, llm_syscall) 这个元组
                    # 所以 syscall_obj 应该是 tasks_with_indices[original_idx][1]
                    # 修正注释：enumerate(tasks_with_indices) 生成 (0, tasks_with_indices[0]), (1, tasks_with_indices[1]), ...
                    # future_to_original_index[future] 是 enumerate 生成的 0, 1, 2, ...
                    # 所以 syscall_obj = tasks_with_indices[future_to_original_index[future]] 是正确的
                    syscall_obj_tuple = tasks_with_indices[original_idx] # This is (outer_original_idx, llm_syscall_obj)
                    # The actual syscall object is the second element of the tuple
                    syscall_obj = syscall_obj_tuple[1] 

                    try:
                        # 获取线程执行结果，结果是 (syscall_obj, LLMResponse) 元组
                        result_tuple = future.result()
                        # 将原始索引和结果元组添加到批次结果列表中
                        batch_results.append((original_idx, result_tuple))
                    except Exception as exc:
                        # 捕获在 execute_llm_syscall 线程内部发生的异常
                        logger.error(f"Error executing syscall for original index {original_idx} on model '{model_config.name}': {exc}", exc_info=False) # 记录错误日志
                        # 为发生错误的特定任务创建一个错误响应
                        error_response = self._handle_completion_error(exc, model_config.name)
                        # 将原始索引和包含错误响应的元组添加到结果列表中
                        batch_results.append((original_idx, (syscall_obj, error_response))) # 返回与 syscall 关联的错误响应

        except Exception as batch_exc:
            # 捕获内层 ThreadPoolExecutor 设置或管理过程中发生的严重错误
            logger.error(f"Critical error processing batch for model '{model_config.name}': {batch_exc}", exc_info=True)
            # 重新抛出异常，以便外层的线程池错误处理逻辑能够捕获它
            raise batch_exc

        # 记录日志：完成该模型上的任务批次处理
        logger.info(f"Finished processing batch for model '{model_config.name}'.")
        # 返回处理结果列表
        return batch_results

    
    def execute_llm_syscall(
            self,
            model_idx,
            llm_syscall,
            temperature: float = 0.0 # 注意：这个默认值在函数体内部被覆盖
        ) -> tuple[LLMQuery, LLMResponse]: # Return tuple of (syscall, response)
            """
            Execute a single LLM syscall request. Handles setup, execution, and response processing.
            # 执行单个 LLM 系统调用请求。处理设置、执行和响应处理。

            Args:
                model_idx: Index of the LLM configuration to use.
                        # 要使用的 LLM 配置的索引。
                llm_syscall: LLMQuery object containing the request.
                        # 包含请求的 LLMQuery 对象。
                temperature: Default temperature (overridden by query if specified).
                        # 默认温度（如果查询中指定了，则会被覆盖）。

            Returns:
                A tuple containing the original LLMQuery object and the resulting LLMResponse.
                # 包含原始 LLMQuery 对象和生成的 LLMResponse 的元组。
            """
            # 根据模型索引获取模型配置对象
            model_config = self.llm_configs[model_idx]
            # 获取模型名称
            model_name = model_config.name
            # 获取实际的模型对象或标识符 (ID)，用于后续调用
            model_identifier = self.llms[model_idx] # This is the actual model object or string ID
            # 从模型配置中获取 API 的基础 URL (hostname)
            api_base = model_config.hostname # Use hostname from the validated config

            # 最外层的 try-except 块，捕获函数内部所有未处理的异常
            try:
                # --- 参数提取和验证 (Parameter Extraction and Validation) ---
                # 内层 try-except 块，专门处理参数提取和验证过程中的错误
                try:
                    # 从 LLMQuery 对象中提取消息列表
                    messages = llm_syscall.query.messages
                    # 从 LLMQuery 对象中提取工具列表
                    tools = llm_syscall.query.tools
                    # 从 LLMQuery 对象中提取消息返回类型
                    message_return_type = llm_syscall.query.message_return_type
                    # 从 LLMQuery 对象中提取响应格式
                    response_format = llm_syscall.query.response_format
                    # 从 LLMQuery 对象中提取温度参数，如果未设置则使用默认值 1.0
                    temperature = llm_syscall.query.temperature if llm_syscall.query.temperature is not None else 1.0 # Default temp if not set
                    # 从 LLMQuery 对象中提取最大生成 token 数，如果未设置则使用默认值 1000
                    max_tokens = llm_syscall.query.max_new_tokens if llm_syscall.query.max_new_tokens is not None else 1000 # Default max tokens

                    # 基本验证：检查消息列表是否存在且不为空
                    if not messages or not isinstance(messages, list):
                        raise ValueError("Syscall query must contain a non-empty list of messages.")
                    # 可以根据需要添加更多验证（例如，角色/内容结构）

                # 捕获属性访问错误（例如，LLMQuery 对象缺少预期的属性）
                except AttributeError as e:
                    logger.error(f"Syscall object missing expected attributes: {e}", exc_info=True)
                    # 返回一个包含错误信息的 LLMResponse
                    return (llm_syscall, LLMResponse(
                        response_message=None,
                        error=f"Missing attribute: {e}", finished=True, status_code=400
                    ))
                # 捕获验证失败错误（例如，消息列表为空）
                except ValueError as e:
                    logger.error(f"Syscall validation failed: {e}", exc_info=True)
                    # 返回一个包含错误信息的 LLMResponse
                    return (llm_syscall, LLMResponse(
                        response_message=None,
                        error=str(e), finished=True, status_code=400
                    ))

                # 设置当前 syscall 的状态为 "executing"，表示开始执行
                llm_syscall.set_status("executing")
                # 记录 syscall 开始执行的时间戳
                llm_syscall.set_start_time(time.time())

                # --- 工具准备 (Tool Preparation) ---
                # 初始化准备好的工具变量
                prepared_tools = None
                # 如果查询中指定了工具
                if tools:
                    # 尝试处理工具列表（例如，将斜杠转换为双下划线）
                    try:
                        prepared_tools = slash_to_double_underscore(tools)
                    # 如果工具处理过程中出错
                    except Exception as e:
                        logger.error(f"Error processing tools for syscall: {e}", exc_info=True)
                        # 返回一个包含工具处理错误信息的 LLMResponse
                        return (llm_syscall, LLMResponse(
                            response_message=None,
                            error=f"Tool processing error: {e}", finished=True, status_code=400
                        ))
                
                # --- 模型响应生成 (Model Response Generation) ---
                # 尝试调用模型获取响应
                try:
                    # 调用内部方法 _get_model_response 来与 LLM 后端交互
                    completed_response, finished = self._get_model_response(
                        model_name=model_name, # 模型名称
                        model=model_identifier, # 模型对象或 ID
                        messages=messages, # 提取消息
                        tools=prepared_tools, # 使用准备好的工具
                        llm_syscall=llm_syscall, # 原始 syscall 对象
                        api_base=api_base, # API 基础 URL
                        message_return_type=message_return_type, # 消息返回类型
                        response_format=response_format, # 响应格式
                        temperature=temperature, # 温度
                        max_tokens=max_tokens # 最大 token 数
                    )
                # 捕获 _get_model_response 方法内部发生的错误（如 API 错误、超时等）
                except Exception as e:
                    # 记录警告日志，因为这个错误会被 _handle_completion_error 处理
                    logger.warning(f"Model response generation failed for {model_name}: {e}") # Warning level as it's handled
                    # 调用错误处理方法，生成一个错误响应
                    return (llm_syscall, self._handle_completion_error(e, model_name))

                # --- 响应处理 (Response Processing) ---
                # 尝试处理从模型获取的原始响应
                try:
                    # 调用内部方法 _process_response 来解析和格式化模型响应
                    processed_response = self._process_response(
                        completed_response=completed_response, # 原始响应
                        finished=finished, # 响应是否完成的标志
                        tools=tools, # 传递原始工具（如果处理逻辑需要上下文）
                        model=model_identifier, # 传递模型标识符（如果处理逻辑需要）
                        message_return_type=message_return_type # 消息返回类型
                    )
                    # 返回包含处理后响应的元组
                    return (llm_syscall, processed_response)

                # 捕获响应处理过程中的错误
                except Exception as e:
                    logger.error(f"Failed to process LLM response for {model_name}: {e}", exc_info=True)
                    # 返回一个包含响应处理错误信息的 LLMResponse
                    return (llm_syscall, LLMResponse(
                        response_message=None,
                        error=f"Response processing error: {e}",
                        finished=True, # 即使处理失败，也标记为完成
                        status_code=500
                    ))

            # 捕获 execute_llm_syscall 函数内部所有未被其他 except 块捕获的意外错误
            except Exception as e:
                logger.error(f"Unexpected critical error during syscall execution for {model_name}: {e}", exc_info=True)
                # 尝试在返回之前更新 syscall 的状态为 "error"
                try:
                    llm_syscall.set_status("error")
                except Exception:
                    pass # 忽略在错误处理期间更新状态时可能发生的错误

                # 返回一个包含未处理异常信息的 LLMResponse
                return (llm_syscall, LLMResponse(
                    response_message=None,
                    error=f"Unhandled exception: {str(e)}",
                    finished=True,
                    status_code=500
                ))

    def _get_model_response(
        self, 
        model_name: str,
        model: Union[str, HfLocalBackend, OpenAI],
        messages: List[Dict],
        tools: Optional[List],
        llm_syscall,
        api_base: Optional[str] = None,
        message_return_type: Optional[str] = "text",
        response_format: Optional[Dict[str, Dict]] = None,
        temperature: float = 1.0,
        max_tokens: int = 1000
    ) -> tuple[Union[str, List, Dict], bool]: # Return type depends on success/tool use
        """
        Get response from the specific model backend. Handles API calls and context management.
        Raises exceptions on failure (e.g., API errors, timeouts).

        Args:
            model_name: Name of the model (for logging/errors).
            model: The LLM model instance or LiteLLM identifier string.
            messages: Prepared messages.
            tools: Optional list of tools (with double underscores).
            llm_syscall: The syscall object (for context manager).
            api_base: Optional API base URL.
            message_return_type: Expected return type ("json" or "text").
            response_format: Optional response format specification.
            temperature: Temperature parameter.
            max_tokens: Max tokens parameter.

        Returns:
            Tuple of (model_response, finished_flag). Model response can be str, list (tool calls), or dict (json).
        
        Raises:
            Various exceptions from API calls (APIError, Timeout, etc.) or context manager.
        """
        start_time = time.time()
        logger.debug(f"[{model_name}] Getting model response. Tools: {'Yes' if tools else 'No'}, Type: {message_return_type}, Temp: {temperature}, MaxTokens: {max_tokens}")

        try:
            # --- Context Management Handling ---
            if self.use_context_manager and self.context_manager:
                pid = llm_syscall.get_pid()
                time_limit = llm_syscall.get_time_limit()
                # Assuming generate_response_with_interruption handles its own internal errors
                # or propagates them up. Add try-except here if it can fail before calling the model.
                logger.debug(f"[{model_name}] Using context manager (PID: {pid}, Limit: {time_limit}s)")
                completed_response, finished = self.context_manager.generate_response_with_interruption(
                    model_name=model_name,
                    model=model, # Pass the actual model object/ID
                    messages=messages,
                    tools=tools, # Pass processed tools
                    pid=pid,
                    time_limit=time_limit,
                    message_return_type=message_return_type,
                    response_format=response_format,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    api_base=api_base # Pass api_base to context manager if needed
                )
                # The context manager should return the raw response (str, dict, or tool call list)
                # It might raise exceptions if interrupted or if the underlying call fails.
                logger.debug(f"[{model_name}] Context manager returned. Finished: {finished}")
                return completed_response, finished

            # --- Direct Model Call Handling (No Context Manager) ---
            else:
                logger.debug(f"[{model_name}] Calling model directly.")
                completion_kwargs = {
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens
                }

                # Add tools if provided (use processed tool names)
                if tools:
                    completion_kwargs["tools"] = tools
                    completion_kwargs["tool_choice"] = "auto" # Or "required" if always needed? Let model decide.

                # Add JSON formatting if requested
                # Note: Some models handle "format" kwarg, others "response_format". LiteLLM standardizes.
                if message_return_type == "json":
                    # Standard way via response_format
                    completion_kwargs["response_format"] = {"type": "json_object"}
                    if response_format: # Allow more specific schema if provided
                        # Be careful: merging might be complex depending on provider support
                        logger.warning(f"[{model_name}] Overriding standard JSON format with provided response_format schema. Compatibility depends on model.")
                        completion_kwargs["response_format"] = response_format

                # Add API base if provided (primarily for LiteLLM string models)
                if api_base and isinstance(model, str):
                    completion_kwargs["api_base"] = api_base
                    logger.debug(f"[{model_name}] Using api_base: {api_base}")


                # --- Execute Call Based on Model Type ---
                if isinstance(model, str):
                    # Use LiteLLM completion
                    logger.debug(f"[{model_name}] Calling litellm.completion for model: {model}")
                    # LiteLLM raises specific exceptions on failure
                    response = litellm.completion(model=model, **completion_kwargs)
                    logger.debug(f"[{model_name}] LiteLLM response received.")
                    
                    logger.info(f"Model usage: {response.usage}")
                    # Extract content or tool calls from LiteLLM response
                    message = response.choices[0].message
                    if tools:
                        # if message.tool_calls:
                        # Decode directly here or let _process_response handle?
                        # Let's return the raw tool calls for _process_response
                        # logger.debug(f"[{model_name}] LiteLLM returned tool calls: {message.tool_calls}")
                        # decoded_calls = decode_litellm_tool_calls(response) # Assuming this returns the desired list format
                        return response, True # Return raw tool calls
                    else:
                        # logger.debug(f"[{model_name}] LiteLLM returned content: {message.content[:100]}...")
                        return message.content, True

                elif isinstance(model, OpenAI):
                    # Use OpenAI client (for vLLM, SGLang, or direct OpenAI)
                    logger.debug(f"[{model_name}] Calling OpenAI client for model: {model_name}")
                    # OpenAI client raises specific exceptions
                    response = model.chat.completions.create(
                        model=model_name, # Pass the specific model name if needed by the endpoint
                        **completion_kwargs
                    )
                    logger.debug(f"[{model_name}] OpenAI client response received.")

                    message = response.choices[0].message
                    if message.tool_calls:
                        # logger.debug(f"[{model_name}] OpenAI client returned tool calls: {message.tool_calls}")
                        return message.tool_calls, True # Return raw tool calls
                    else:
                        # logger.debug(f"[{model_name}] OpenAI client returned content: {message.content[:100]}...")
                        return message.content, True

                elif isinstance(model, HfLocalBackend):
                    # Use Hugging Face local backend
                    logger.debug(f"[{model_name}] Calling HfLocalBackend.generate")
                    # Prepare messages specifically for HF backend if needed
                    if tools:
                        # HfLocalBackend expects tools merged into messages
                        final_messages = merge_messages_with_tools(messages, tools)
                        completion_kwargs["messages"] = final_messages
                    elif message_return_type == "json":
                        # HfLocalBackend expects JSON format instruction merged
                        final_messages = merge_messages_with_response_format(messages, response_format or {"type": "json_object"})
                        completion_kwargs["messages"] = final_messages
                    # Remove tool/format kwargs as they are merged into messages for HF
                    completion_kwargs.pop("tools", None)
                    completion_kwargs.pop("tool_choice", None)
                    completion_kwargs.pop("response_format", None)
                    
                    # HfLocalBackend generate might raise its own errors
                    generated_text = model.generate(**completion_kwargs)
                    # logger.debug(f"[{model_name}] HfLocalBackend generated: {generated_text[:100]}...")
                    # HfLocalBackend returns a single string. Tool/JSON decoding happens in _process_response.
                    return generated_text, True


        except (APIError, APITimeoutError, APIConnectionError, RateLimitError, AuthenticationError, BadRequestError) as api_err:
            # Catch specific API/LiteLLM errors and re-raise them for _handle_completion_error
            logger.warning(f"[{model_name}] API call failed: {type(api_err).__name__} - {api_err}")
            raise api_err # Propagate the specific error
        except Exception as e:
            # Catch any other unexpected error during the call
            logger.error(f"[{model_name}] Unexpected error during model response retrieval: {e}", exc_info=True)
            # Wrap in a generic Exception or re-raise? Re-raise for now.
            raise e # Propagate for handling upstream
        finally:
            end_time = time.time()
            logger.debug(f"[{model_name}] _get_model_response took {end_time - start_time:.2f} seconds.")


    def _process_response(
        self,
        completed_response: Union[str, List, Dict], # Raw response: str, list of tool calls (OpenAI/LiteLLM style), or dict (JSON)
        finished: bool,
        tools: Optional[List] = None, # Original tools (with slashes) might be needed for context
        model: Union[str, OpenAI, HfLocalBackend] = None, # Model identifier/object
        message_return_type: Optional[str] = None # "json" or "text"
    ) -> LLMResponse:
        """
        Process the raw model's response into a structured LLMResponse.
        Handles tool call decoding and JSON parsing.

        Args:
            completed_response: Raw response from _get_model_response.
            finished: Flag indicating if the generation finished.
            tools: Original list of tools provided in the request (with slashes).
            model: The model identifier or object used.
            message_return_type: Expected return type ("json" or "text").

        Returns:
            Formatted LLMResponse.
        """
        logger.debug(f"Processing response. Finished: {finished}, Type: {type(completed_response)}, Expected: {message_return_type}")
        
        try:
            # --- Tool Call Handling ---
            # Check if tools were expected *and* if the response looks like tool calls
            if tools:
                # if isinstance(completed_response, list) and all(hasattr(item, 'function') for item in completed_response):
                # Likely OpenAI/LiteLLM style tool calls list
                if isinstance(model, str) or isinstance(model, OpenAI):
                    logger.debug("Processing list of tool calls (OpenAI/LiteLLM style).")
                    try:
                        # Need to convert OpenAI/LiteLLM ToolCall objects to our dict format
                        decoded_calls = decode_litellm_tool_calls(completed_response) # Wrap for decoder
                        final_tool_calls = double_underscore_to_slash(decoded_calls)
                        logger.debug(f"Decoded tool calls: {final_tool_calls}")
                        return LLMResponse(
                            response_message=None,
                            tool_calls=final_tool_calls,
                            finished=finished,
                            status_code=200
                        )
                    except Exception as e:
                        logger.error(f"Error decoding LiteLLM/OpenAI tool calls: {e}", exc_info=True)
                        return LLMResponse(
                            response_message=None,
                            error=f"Tool call decoding error: {e}",
                            finished=True, # Treat as finished with error
                            status_code=500
                        )
                elif isinstance(model, HfLocalBackend) and isinstance(completed_response, str):
                    # HF models return text that needs parsing for tool calls
                    logger.debug("Attempting to decode tool calls from HfLocalBackend string response.")
                    try:
                        # decode_hf_tool_calls expects the raw string
                        tool_calls = decode_hf_tool_calls(completed_response)
                        if tool_calls: # Check if decoding was successful
                            tool_calls = double_underscore_to_slash(tool_calls)
                            logger.debug(f"Decoded HF tool calls: {tool_calls}")
                            return LLMResponse(
                                response_message=None, # No text message if tools were called
                                tool_calls=tool_calls,
                                finished=finished, # Usually True for HF unless streaming implemented differently
                                status_code=200
                            )
                        else:
                            # Model tried to call tools but failed, or just generated text?
                            logger.warning("HfLocalBackend response received when tools expected, but decode_hf_tool_calls returned empty. Treating as text.")
                            # Fall through to text/JSON processing
                            pass
                    except Exception as e:
                        logger.error(f"Error decoding tool calls from HfLocalBackend response: {e}", exc_info=True)
                        return LLMResponse(
                            response_message=None,
                            error=f"Tool call decoding error: {e}",
                            finished=True,
                            status_code=500
                        )
                # else: Handle cases where tools were expected but response isn't recognized tool format?
                #      For now, fall through to text/JSON processing.

            # --- Plain Text Response Handling ---
            if isinstance(completed_response, str):
                logger.debug("Processing as plain text response.")
                return LLMResponse(
                    response_message=completed_response,
                    finished=finished,
                    status_code=200
                )

            # --- Fallback for Unexpected Types ---
            logger.warning(f"Unexpected response type received in _process_response: {type(completed_response)}. Content: {str(completed_response)[:200]}...")
            # Attempt to convert to string as a last resort
            try:
                fallback_message = str(completed_response)
                return LLMResponse(
                    response_message=fallback_message,
                    finished=finished, # Assume finished?
                    status_code=200, # Or maybe an error code? Let's assume success but log warning.
                    error="Warning: Unexpected response type processed."
                )
            except Exception as str_e:
                logger.error(f"Could not convert unexpected response type {type(completed_response)} to string: {str_e}")
                return LLMResponse(
                    response_message=None,
                    error=f"Cannot handle type {type(completed_response)}",
                    finished=True,
                    status_code=500
                )

        except Exception as e:
            # Catch-all for errors during the processing itself
            logger.error(f"Critical error during response processing: {e}", exc_info=True)
            return LLMResponse(
                response_message=None,
                error=f"Unhandled processing exception: {e}",
                finished=True, # Mark as finished even if processing failed
                status_code=500
            )
