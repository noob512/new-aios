# -*- coding: utf-8 -*-
"""
AIOS 内核启动脚本
该脚本使用 FastAPI 框架创建一个后端服务，负责初始化和管理 AIOS 的核心组件（LLM、Memory、Storage、Tool、Scheduler、Agent Factory），
并提供 REST API 接口供外部（如 aios-sdk 或终端）与这些组件交互。
"""

# --- 标准库导入 ---
from typing_extensions import Literal  # 用于定义字面量类型，限制 QueryRequest.query_type 的取值
from fastapi import FastAPI, HTTPException, Request  # FastAPI 框架核心类和异常
from pydantic import BaseModel, model_validator  # Pydantic 用于数据验证和解析
from typing import Optional, Dict, Any, Union  # Python 类型提示
from dotenv import load_dotenv  # 从 .env 文件加载环境变量
import traceback  # 用于打印详细的异常堆栈信息
import json  # JSON 编解码
import logging  # Python 日志记录
import yaml  # YAML 编解码 (虽然这里导入了但未使用，可能在其他地方用到或为预留)
import os  # 操作系统接口
from datetime import datetime  # 日期时间处理
from pathlib import Path  # 路径操作

# --- AIOS 内部模块导入 ---
# Hook 模块：用于初始化 AIOS 各个核心组件
from aios.hooks.modules.llm import useCore
from aios.hooks.modules.memory import useMemoryManager
from aios.hooks.modules.storage import useStorageManager
from aios.hooks.modules.tool import useToolManager
from aios.hooks.modules.agent import useFactory
# 调度器：FIFO (先进先出) 和 RR (Round Robin) 两种
from aios.hooks.modules.scheduler import fifo_scheduler_nonblock as fifo_scheduler
from aios.hooks.modules.scheduler import rr_scheduler_nonblock as rr_scheduler

# SysCall (系统调用)：用于代理组件之间的调用
from aios.syscall.syscall import useSysCall
# 配置管理器：读取和管理 config.yaml 配置文件
from aios.config.config_manager import config

# 各组件的查询/响应模型定义 (用于 API 数据验证)
from cerebrum.llm.apis import LLMQuery, LLMResponse
from cerebrum.memory.apis import MemoryQuery, MemoryResponse
from cerebrum.tool.apis import ToolQuery, ToolResponse
from cerebrum.storage.apis import StorageQuery, StorageResponse

# FastAPI 中间件：处理跨域资源共享 (CORS)
from fastapi.middleware.cors import CORSMiddleware

# 异步库
import asyncio
# Web 服务器
import uvicorn

# 深拷贝
import copy

# 加载 .env 文件中的环境变量
load_dotenv()

# --- FastAPI 应用初始化 ---
# 创建 FastAPI 应用实例
app = FastAPI()

# 添加 CORS 中间件，允许所有来源访问（生产环境中应更严格配置）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境中应修改此设置！
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 全局变量 ---
# 存储当前活跃的组件实例
global active_components 
active_components = {
    "llm": None,      # LLM 核心实例
    "storage": None,  # 存储管理器实例
    "memory": None,   # 内存管理器实例
    "tool": None      # 工具管理器实例
}

# 存储用户当前选择的 LLM 列表
global selected_llms
selected_llms = {
    "llms": []
}

# 初始化系统调用 (syscall) 功能
execute_request, SysCallWrapper = useSysCall()

# --- 日志配置 ---
# 配置根日志记录器
logging.basicConfig(
    level=logging.DEBUG,  # 设置日志级别为 DEBUG
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 日志格式
    handlers=[
        logging.StreamHandler()  # 输出到控制台
    ]
)

# 获取当前模块的 logger
logger = logging.getLogger(__name__)

# --- Pydantic 模型定义 (用于 API 请求/响应数据验证) ---

class LLMConfig(BaseModel):
    """LLM 配置模型"""
    llm_name: str  # LLM 名称
    max_gpu_memory: dict | None = None  # GPU 内存限制
    eval_device: str = "cuda:0"  # 评估设备
    max_new_tokens: int = 2048  # 生成的最大 token 数
    log_mode: str = "INFO"  # 日志模式
    llm_backend: str = "default"  # LLM 后端类型
    api_key: str | None = None  # API 密钥

class StorageConfig(BaseModel):
    """存储配置模型"""
    root_dir: str = "root"  # 根目录
    use_vector_db: bool = False  # 是否使用向量数据库
    vector_db_config: Optional[Dict[str, Any]] = None  # 向量数据库配置

class MemoryConfig(BaseModel):
    """内存配置模型"""
    memory_limit: int = 104857600  # 内存限制 (100MB in bytes)
    eviction_k: int = 10  # 驱逐策略参数
    custom_eviction_policy: Optional[str] = None  # 自定义驱逐策略

class ToolManagerConfig(BaseModel):
    """工具管理器配置模型"""
    allowed_tools: Optional[list[str]] = None  # 允许的工具列表
    custom_tools: Optional[Dict[str, Any]] = None  # 自定义工具

class SchedulerConfig(BaseModel):
    """调度器配置模型"""
    log_mode: str = "INFO"  # 日志模式
    max_workers: int = 64  # 最大工作线程数
    custom_syscalls: Optional[Dict[str, Any]] = None  # 自定义系统调用

class AgentSubmit(BaseModel):
    """提交 Agent 的请求模型"""
    agent_id: str  # Agent ID
    agent_config: Dict[str, Any]  # Agent 配置

class QueryRequest(BaseModel):
    """通用查询请求模型"""
    agent_name: str  # 发起查询的 Agent 名称
    query_type: Literal["llm", "tool", "storage", "memory"]  # 查询类型
    query_data: LLMQuery | ToolQuery | StorageQuery | MemoryQuery  # 查询数据

    # 模型验证器：在数据解析前尝试将 query_data 转换为正确的 Pydantic 模型类型
    @model_validator(mode='before')
    def convert_query_data(cls, data: Any) -> Any:
        if isinstance(data, dict):
            query_type = data.get('query_type')
            query_data = data.get('query_data')

            if not query_type or not query_data:
                return data

            # 定义查询类型到模型的映射
            type_mapping = {
                'llm': LLMQuery,
                'tool': ToolQuery,
                'storage': StorageQuery,
                'memory': MemoryQuery
            }

            target_type = type_mapping.get(query_type)
            # 如果 query_data 是字典且类型不匹配，则尝试转换
            if target_type and isinstance(query_data, dict) and not isinstance(query_data, target_type):
                try:
                    data['query_data'] = target_type(**query_data)
                except Exception as e:
                    # 转换失败则保持原样
                    pass
        return data

# --- 组件初始化函数 ---

def initialize_llm_cores(config: dict) -> Any:
    """
    根据传入的配置字典初始化 LLM (大语言模型) 核心实例。

    Args:
        config (dict): 包含 LLM 初始化所需参数的配置字典。
                       通常包含 'models', 'log_mode', 'use_context_manager' 等键。

    Returns:
        Any: 初始化成功的 LLM 核心实例（可能是单个实例或实例列表/管理器），如果初始化失败则返回 None。
    """
    try:
        # 从传入的配置字典中获取 LLM 模型配置列表
        llm_configs = config.get("models", [])
        
        # 如果配置列表为空，说明没有指定要初始化的模型，抛出错误
        if not llm_configs:
            raise ValueError("没有配置 LLM 模型")
            
        # 从配置中获取日志模式，默认为 "console"
        log_mode = config.get("log_mode", "console")
        
        # 从配置中获取是否使用上下文管理器的标志，默认为 False
        use_context_manager = config.get("use_context_manager", False)
        
        # 调用底层的 `useCore` 函数来实际执行 LLM 核心的初始化逻辑
        # 该函数接收模型配置列表、日志模式和上下文管理器标志作为参数
        llms = useCore(
            llm_configs=llm_configs,
            log_mode=log_mode,
            use_context_manager=use_context_manager
        )
        
        # 检查初始化结果
        if llms:
            # 如果返回了有效的 LLM 实例，打印成功信息并返回该实例
            print("✅ LLM cores initialized")
            return llms
        
        # 如果 useCore 返回了 None 或其他假值，抛出错误
        raise ValueError("LLM core initialization returned None")
        
    except Exception as e:
        # 捕获初始化过程中可能发生的任何异常，并打印错误信息
        print(f"⚠️ Error initializing LLM core: {str(e)}")
        # 初始化失败时返回 None
        return None

def initialize_storage_manager(storage_config: dict) -> Any:
    """根据配置初始化存储管理器"""
    try:
        storage_manager = useStorageManager(
            root_dir=storage_config.get("root_dir", "root"),
            use_vector_db=storage_config.get("use_vector_db", True),
            **(storage_config.get("vector_db_config", {}) or {}), # 解包向量数据库配置
        )
        print("✅ Storage manager initialized")
        return storage_manager
    except Exception as e:
        print(f"❌ Storage setup failed: {str(e)}")
        raise Exception(f"Failed to initialize storage manager: {str(e)}")

def initialize_memory_manager(memory_config: dict, storage_manager: Any) -> Any:
    """根据配置初始化内存管理器 (依赖于存储管理器)"""
    try:
        memory_manager = useMemoryManager(
            log_mode=memory_config.get("log_mode", "console"),
        )
        print("✅ Memory manager initialized")
        return memory_manager
    except Exception as e:
        print(f"❌ Memory setup failed: {str(e)}")
        raise Exception(f"Failed to initialize memory manager: {str(e)}")

def initialize_tool_manager() -> Any:
    """初始化工具管理器"""
    try:
        print("\n[DEBUG] ===== Setting up Tool Manager =====")
        tool_manager = useToolManager()
        print("✅ Tool manager initialized")
        return tool_manager
    except Exception as e:
        error_msg = str(e)
        stack_trace = traceback.format_exc()
        print(f"[ERROR] Tool Manager Setup Failed: {error_msg}")
        print(f"[ERROR] Stack Trace:\n{stack_trace}")
        raise Exception({
            "error": "Failed to initialize tool manager",
            "message": error_msg,
            "traceback": stack_trace
        })

def initialize_scheduler(components: dict, scheduler_config: dict) -> Any:
    """根据配置和组件初始化调度器"""
    try:
        # 从全局配置中获取 LLM (大语言模型) 的配置信息
        llms_config = config.get_llms_config()
        # 从 LLM 配置中判断是否启用了上下文管理器功能
        use_context = llms_config.get("use_context_manager", False)

        # 根据 use_context 的布尔值来决定实例化哪个调度器
        if use_context:
            # 如果启用了上下文管理，则实例化 Round Robin (轮询) 调度器
            # 该调度器会轮询分配任务给不同的 LLM
            scheduler = rr_scheduler(
                llm=components["llms"],           # 传入 LLM 组件
                memory_manager=components["memory"], # 传入内存管理器组件
                storage_manager=components["storage"], # 传入存储管理器组件
                tool_manager=components["tool"],     # 传入工具管理器组件
                # 从调度器配置中获取日志模式，如果未指定则默认为 "console"
                log_mode=scheduler_config.get("log_mode", "console"),
                # 以下 syscall 参数当前均设置为 None，可能用于系统级调用或钩子函数
                get_llm_syscall=None,
                get_memory_syscall=None,
                get_storage_syscall=None,
                get_tool_syscall=None,
            )
        else:
            # 如果未启用上下文管理，则实例化 FIFO (先进先出) 调度器
            # 该调度器按照任务到达的顺序进行处理
            scheduler = fifo_scheduler(
                llm=components["llms"],           # 传入 LLM 组件
                memory_manager=components["memory"], # 传入内存管理器组件
                storage_manager=components["storage"], # 传入存储管理器组件
                tool_manager=components["tool"],     # 传入工具管理器组件
                # 从调度器配置中获取日志模式，如果未指定则默认为 "console"
                log_mode=scheduler_config.get("log_mode", "console"),
                # 以下 syscall 参数当前均设置为 None
                get_llm_syscall=None,
                get_memory_syscall=None,
                get_storage_syscall=None,
                get_tool_syscall=None,
            )
        # 调用调度器的 start 方法，启动调度器的运行循环
        scheduler.start()
        # 打印成功初始化并启动调度器的提示信息
        print("✅ Scheduler initialized and started")
        # 返回已启动的调度器实例
        return scheduler
    
    except Exception as e: # 捕获初始化或启动过程中可能发生的任何异常
        # 打印调度器设置失败的错误信息
        print(f"❌ Scheduler setup failed: {str(e)}")
        # 抛出一个更具描述性的异常，说明调度器初始化失败
        raise Exception(f"Failed to initialize scheduler: {str(e)}")
    
    except Exception as e: # 捕获初始化或启动过程中可能发生的任何异常
        # 打印调度器设置失败的错误信息
        print(f"❌ Scheduler setup failed: {str(e)}")
        # 抛出一个更具描述性的异常，说明调度器初始化失败
        raise Exception(f"Failed to initialize scheduler: {str(e)}")

def initialize_agent_factory(agent_factory_config: dict) -> dict:
    """根据配置初始化 Agent 工厂"""
    try:
        # 获取用于提交和等待 Agent 执行的函数
        submit_agent, await_agent_execution = useFactory(
            log_mode=agent_factory_config.get("log_mode", "console"),
            max_workers=agent_factory_config.get("max_workers", 64)
        )
        print("✅ Agent factory initialized")
        return {
            "submit": submit_agent,  # 提交函数
            "await": await_agent_execution,  # 等待结果函数
        }
    except Exception as e:
        print(f"❌ Agent factory setup failed: {str(e)}")
        raise Exception(f"Failed to initialize agent factory: {str(e)}")

def initialize_components() -> dict:
    """
    按依赖顺序初始化所有核心组件
    
    Returns:
        dict: 包含所有已初始化组件的字典，键为组件名称，值为组件实例。
              如果初始化失败，则抛出异常。
    """
    # 初始化一个字典，用于存储各组件的实例
    components = {
        "llms": None,        # LLM 核心管理器
        "storage": None,     # 存储管理器
        "memory": None,      # 内存管理器
        "tool": None,        # 工具管理器
        "scheduler": None,   # 调度器
        "factory": None      # Agent 工厂
    }
    
    try:
        # 从全局配置管理器获取各组件的配置信息
        llms_config = config.get_llms_config()              # 获取 LLM 配置
        storage_config = config.get_storage_config()        # 获取存储配置
        memory_config = config.get_memory_config()          # 获取内存配置
        scheduler_config = config.get_scheduler_config()    # 获取调度器配置
        agent_factory_config = config.get_agent_factory_config() # 获取 Agent 工厂配置

        # --- 按照组件间的依赖关系顺序进行初始化 ---

        # 1. 初始化 LLM 核心管理器，它通常不依赖其他组件
        components["llms"] = initialize_llm_cores(llms_config)
        
        # 2. 初始化存储管理器，它通常也不依赖其他自定义组件
        components["storage"] = initialize_storage_manager(storage_config)
        
        # 3. 验证存储管理器是否成功初始化，因为后续组件可能依赖它
        if not components["storage"]:
            raise Exception("Storage manager must be initialized first")
        
        # 4. 初始化内存管理器，它可能需要存储管理器来持久化或管理数据
        print(memory_config)  # 调试打印内存配置
        components["memory"] = initialize_memory_manager(memory_config, components["storage"])
        print("memory manager: ", components["memory"])  # 调试打印内存管理器实例

        # 5. 初始化工具管理器，它可能不直接依赖其他组件，或依赖关系简单
        components["tool"] = initialize_tool_manager()

        # --- 验证必需的核心组件是否都已成功初始化 ---
        required_components = ["llms", "memory", "storage", "tool"]
        missing_components = [
            comp for comp in required_components if not components[comp]  # 检查哪些必需组件未初始化
        ]
        
        # 如果存在未初始化的必需组件，则抛出异常
        if missing_components:
            raise Exception(f"Missing required components: {', '.join(missing_components)}")

        # --- 初始化依赖于上述核心组件的高级组件 ---

        # 6. 初始化调度器，它需要知道 LLMs, Memory, Storage, Tool 等资源才能进行调度
        components["scheduler"] = initialize_scheduler(components, scheduler_config)
        
        # 7. 初始化 Agent 工厂，它可能需要使用 LLMs, Memory, Tool 等来创建 Agent
        components["factory"] = initialize_agent_factory(agent_factory_config)

        # 所有组件初始化成功，打印成功信息
        print("✅ All components initialized successfully")
        return components  # 返回包含所有组件实例的字典

    # 捕获初始化过程中可能发生的任何异常
    except Exception as e:
        # 打印失败信息
        print(f"❌ Component initialization failed: {str(e)}")
        # 重新抛出异常，以便上层调用者可以处理
        raise

# --- 启动时初始化组件 ---
# 在应用启动时调用初始化函数，将返回的组件实例赋值给全局变量
active_components = initialize_components()

def restart_kernel():
    """重启内核服务，重新加载配置并重新初始化组件"""
    try:
        # 清理现有组件 (注释掉了清理逻辑)
        # for component in ["llms", "memory", "storage", "tool"]:
        #     if active_components[component]:
        #         if hasattr(active_components[component], "cleanup"):
        #             active_components[component].cleanup()
        #         active_components[component] = None
        
        # 重新初始化组件
        active_components = initialize_components() # 注意：这里重新定义了局部变量 active_components
        if not active_components:
            raise Exception("Failed to initialize components")
            
        print("✅ All components reinitialized successfully")
        
    except Exception as e:
        print(f"❌ Error restarting kernel: {str(e)}")
        print(f"Stack trace: {traceback.format_exc()}")
        raise

# --- FastAPI 路由定义 (API 接口) ---

@app.get("/status")
async def get_server_status():
    """检查服务器是否运行以及核心组件是否已初始化"""
    inactive_components = [
        component for component, instance in active_components.items() if not instance
    ]
    
    if not inactive_components:
        return {"status": "ok", "message": "All core components are active."}
    else:
        return {
            "status": "warning",
            "message": f"Server is running, but some components are inactive: {', '.join(inactive_components)}",
            "inactive_components": inactive_components
        }

@app.post("/user/select/llms")
async def select_llm(request: Request):
    """接收用户选择的 LLM 列表"""
    data = await request.json()
    logger.info(f"Received select LLM request: {data}")

    if data:
        selected_llms["llms"] = copy.deepcopy(data) # 深拷贝以避免外部修改
        return {"status": "success", "message": f"LLMs {selected_llms['llms']} selected"}
    else:
        return {"status": "warning", "message": "No LLM selected"}

@app.get("/user/selected/llms")
async def check_selected_llms():
    """检查是否有已选择的 LLM"""
    if len(selected_llms["llms"]) > 0:
        return {"status": "success", "message": f"LLM {selected_llms['llms']} selected"}
    else:
        return {"status": "warning", "message": "No LLM selected"}
    
@app.get("/get/mcp/server")
async def get_mcp_server():
    """获取 MCP (Model Context Protocol) 服务器脚本路径"""
    mcp_server_script_path = config.get_mcp_server_script_path()
    if os.path.exists(mcp_server_script_path):
        return {
            "status": "success",
            "path": mcp_server_script_path
        }
    else:
        return {"status": "warning", "message": "MCP server not found"}

@app.post("/core/refresh")
async def refresh_configuration():
    """刷新配置并重新初始化组件"""
    try:
        logger.info("Received refresh request")
        config.refresh() # 重新加载 config.yaml
        logger.info("Configuration reloaded")
        restart_kernel() # 重启内核
        logger.info("Kernel restarted")
        return {
            "status": "success", 
            "message": "Configuration refreshed and components reinitialized"
        }
    except Exception as e:
        print(f"Error during refresh: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to refresh configuration: {str(e)}"
        )

@app.get("/core/status")
async def get_status():
    """获取所有核心组件的状态"""
    return {
        component: "active" if instance else "inactive"
        for component, instance in active_components.items()
    }

@app.get("/core/llms/check")
async def check_llms():
    """检查 LLM 核心实例 (返回实例对象本身，通常用于调试)"""
    return {
        active_components["llms"]
    }

@app.get("/core/llms/list")
async def list_llms():
    """列出配置的 LLM 名称列表"""
    if not active_components["llms"]:
        return {
            "status": "warning",
            "message": "LLM core not initialized",
            "llms": []
        }
    try:
        # 从配置文件获取模型列表
        llm_configs = config.get_llms_config().get("models", [])
        
        return {
            "status": "success",
            "llms": llm_configs
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list LLMs: {str(e)}"
        )

# --- Agent 进程管理 ---

# 定义存储进程信息的目录
PROC_DIR = Path("proc")
# 如果目录不存在则创建
PROC_DIR.mkdir(exist_ok=True)

def save_agent_process_info(agent_id: str, execution_id: int, config: Dict[str, Any]):
    """将 Agent 进程信息保存到 JSON 文件"""
    try:
        process_info = {
            "agent_id": agent_id,
            "execution_id": execution_id,
            "status": "running",
            "start_time": datetime.now().isoformat(),
            "config": config,
            "task": config.get("task", "No task specified")
        }
        
        proc_file = PROC_DIR / f"{execution_id}.json"
        with open(proc_file, "w") as f:
            json.dump(process_info, f, indent=2)
            
    except Exception as e:
        print(f"Failed to save process info: {str(e)}")
        # 不抛出异常，因为这不影响核心功能

def update_agent_process_status(execution_id: int, status: str, result: Any = None):
    """更新 Agent 进程的状态和结果"""
    try:
        proc_file = PROC_DIR / f"{execution_id}.json"
        if not proc_file.exists():
            return # 如果文件不存在，直接返回
            
        with open(proc_file) as f:
            process_info = json.load(f)
            
        process_info["status"] = status
        if status == "completed":
            process_info["end_time"] = datetime.now().isoformat()
            process_info["result"] = result
            
        with open(proc_file, "w") as f:
            json.dump(process_info, f, indent=2)
            
    except Exception as e:
        print(f"Failed to update process status: {str(e)}")

@app.get("/agents/ps")
async def list_agent_processes():
    """列出所有 Agent 进程及其状态"""
    try:
        processes = []
        for proc_file in PROC_DIR.glob("*.json"):
            try:
                with open(proc_file) as f:
                    process_info = json.load(f)
                processes.append(process_info)
            except Exception as e:
                print(f"Failed to read process file {proc_file}: {str(e)}")
                continue # 继续读取下一个文件
                
        # 按执行 ID 排序
        processes.sort(key=lambda x: x["execution_id"])
        
        return {
            "status": "success",
            "processes": processes
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list processes: {str(e)}"
        )

# --- API 路由定义 ---
@app.post("/agents/submit") # FastAPI 装饰器，定义一个 POST 路由，路径为 /agents/submit
async def submit_agent(config: AgentSubmit): # 定义一个异步函数 submit_agent，接收一个类型为 AgentSubmit 的参数 config
    """通过 Agent 工厂提交一个 Agent 任务进行执行"""
    
    # --- 检查前置条件 ---
    # 检查 Agent 工厂是否已初始化并存在于 active_components 中
    if "factory" not in active_components or not active_components["factory"]:
        # 如果工厂未初始化，则抛出 HTTP 400 错误
        raise HTTPException(status_code=400, detail="Agent factory not initialized")

    try:
        # --- 调试信息输出 ---
        print(f"\n[DEBUG] ===== Agent Submission =====")
        print(f"[DEBUG] Agent ID: {config.agent_id}")
        print(f"[DEBUG] Task: {config.agent_config.get('task', 'No task specified')}")
        
        # --- 获取并调用提交函数 ---
        # 从全局字典 active_components 中获取已初始化的 factory 组件
        # 并从中提取用于提交任务的 submit 函数
        _submit_agent = active_components["factory"]["submit"]
        
        # 调用获取到的 submit 函数，传入 agent 的名称和具体的任务输入
        # 这个函数会将任务打包并放入调度器队列，返回一个唯一的执行 ID
        execution_id = _submit_agent(
            agent_name=config.agent_id, task_input=config.agent_config["task"]
        )
        
        # --- 记录任务状态 ---
        # 调用辅助函数，将该 Agent 的 ID、执行 ID 和配置信息保存到本地文件
        # 以便后续查询状态和管理
        save_agent_process_info(
            agent_id=config.agent_id,
            execution_id=execution_id,
            config=config.agent_config
        )
        
        # --- 返回成功响应 ---
        # 构造并返回一个 JSON 响应，告知客户端任务已成功提交
        return {
            "status": "success", # 表示请求处理成功
            "execution_id": execution_id, # 返回分配给该任务的唯一执行 ID
            "message": f"Agent {config.agent_id} submitted for execution" # 返回一条成功消息
        }
        
    # --- 异常处理 ---
    except Exception as e: # 捕获所有可能发生的异常
        # 获取异常的字符串描述和完整的堆栈跟踪信息
        error_msg = str(e)
        stack_trace = traceback.format_exc()
        
        # 在服务器日志中打印错误信息和堆栈跟踪
        print(f"[ERROR] Agent submission failed: {error_msg}")
        print(f"[ERROR] Stack Trace:\n{stack_trace}")
        
        # 抛出 HTTP 500 错误，将错误详情返回给客户端
        raise HTTPException(
            status_code=500, # 服务器内部错误状态码
            detail={ # 返回详细的错误信息
                "error": "Failed to submit agent", # 错误类型
                "message": error_msg, # 具体错误消息
                "traceback": stack_trace # 完整的错误堆栈信息 (生产环境可能需要考虑安全性，不直接返回)
            }
        )


@app.get("/agents/{execution_id}/status")
async def get_agent_status(execution_id: int):
    """获取已提交 Agent 的执行状态"""
    # 检查 Agent 工厂是否已初始化
    if "factory" not in active_components or not active_components["factory"]:
        raise HTTPException(status_code=400, detail="Agent factory not initialized")
    try:
        print(f"\n[DEBUG] ===== Checking Agent Status =====")
        print(f"[DEBUG] Execution ID: {execution_id}")

        # 获取等待结果函数
        await_execution = active_components["factory"]["await"]
        try:
            result = await_execution(int(execution_id)) # 等待执行结果
        except FileNotFoundError as e:
            # 如果找不到对应的执行记录
            raise HTTPException(status_code=404, detail=str(e))

        if result is None:
            # 如果结果为 None，说明仍在运行
            return {
                "status": "running",
                "message": "Execution in progress",
                "execution_id": execution_id
            }
            
        # 如果有结果，说明已完成，更新状态文件
        update_agent_process_status(execution_id, "completed", result)
        
        return {
            "status": "completed",
            "result": result,
            "execution_id": execution_id
        }
    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        stack_trace = traceback.format_exc()
        print(f"[ERROR] Failed to get agent status: {error_msg}")
        print(f"[ERROR] Stack Trace:\n{stack_trace}")

        # 将未处理的错误转换为 HTTP 500 异常
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to get agent status",
                "message": error_msg,
                "traceback": stack_trace
            }
        )

@app.post("/core/cleanup")
async def cleanup_components():
    """清理所有活跃的组件"""
    try:
        # 按依赖关系的逆序进行清理
        if active_components.get("scheduler") and hasattr(active_components["scheduler"], "stop"):
            active_components["scheduler"].stop()
        active_components["scheduler"] = None

        # 清理工具管理器
        if active_components.get("tool") and hasattr(active_components["tool"], "cleanup"):
            active_components["tool"].cleanup()
        active_components["tool"] = None
        
        # 清理其他组件
        for component in ["memory", "storage", "llms"]:
            if active_components.get(component):
                if hasattr(active_components[component], "cleanup"):
                    active_components[component].cleanup()
                active_components[component] = None

        # # (注释掉) 清理进程状态文件
        # for proc_file in PROC_DIR.glob("*.json"):
        #     try:
        #         proc_file.unlink()
        #     except Exception as e:
        #         print(f"Failed to remove process file {proc_file}: {str(e)}")

        return {"status": "success", "message": "All components cleaned up"}
    except Exception as e:
        # print(e) # 注释掉的打印语句
        print(f"Failed to cleanup components: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to cleanup components: {str(e)}"
        )

# --- FastAPI 路由定义 ---
@app.post("/query") # 定义一个 POST 路由，路径为 /query，用于处理通用查询请求
async def handle_query(request: QueryRequest): # 定义一个异步处理函数，接收类型为 QueryRequest 的请求体
    """处理通用查询请求，根据 query_type 分发到对应的组件"""
    
    try:
        # --- 根据请求中的 query_type 进行分发 ---
        if request.query_type == "llm": # 如果请求类型是 "llm"
            # --- LLM 查询处理 ---
            # 从请求数据中获取 LLM 配置列表
            query_required_llms = request.query_data.llms 

            # 如果查询没有指定 LLM，但全局已选择 LLM，则使用全局选择的 LLM
            if query_required_llms is None:
                if len(selected_llms["llms"]) > 0:
                    query_required_llms = copy.deepcopy(selected_llms["llms"]) # 深拷贝避免引用问题
                
            else:
                # 如果查询指定了 LLM，检查全局选择的 LLM 列表是否包含所有必需的 LLM
                if len(selected_llms["llms"]) > 0:
                    for required_llm in query_required_llms:
                        # 检查所需 LLM 的名称和提供者是否都在已选择的列表中
                        if not any(required_llm["name"] == sel["name"] and required_llm["provider"] == sel["provider"] 
                                for sel in selected_llms["llms"]):
                            # 如果找不到匹配项，抛出 ValueError
                            raise ValueError(f"Required LLM {required_llm['name']} from {required_llm['provider']} is not selected")
                        
            # 使用请求中的数据和处理后的 LLM 配置，构造一个 LLMQuery 对象
            query = LLMQuery(
                llms=query_required_llms, # LLM 配置列表
                messages=request.query_data.messages, # 对话消息列表
                tools=request.query_data.tools, # 工具列表
                action_type=request.query_data.action_type, # 操作类型（如 operate_file）
                message_return_type=request.query_data.message_return_type, # 消息返回类型
            )
            # 通过 syscall 机制执行请求
            # 使用 asyncio.to_thread 将同步的 execute_request 函数包装成异步任务，以避免阻塞事件循环
            result_dict = await asyncio.to_thread(
                execute_request, # 要调用的同步方法
                request.agent_name, # 第一个参数: 发起请求的代理名称
                query                # 第二个参数: 构造好的 LLMQuery 对象
            )
            
            # 返回执行结果字典
            return result_dict
        
        elif request.query_type == "storage": # 如果请求类型是 "storage"
            # --- 存储查询处理 ---
            # 使用请求数据构造一个 StorageQuery 对象
            query = StorageQuery(
                params=request.query_data.params, # 操作参数
                operation_type=request.query_data.operation_type # 操作类型（如 create_file, retrieve_file 等）
            )
            # 调用 execute_request 执行存储请求，并返回结果
            return execute_request(request.agent_name, query)
            
        elif request.query_type == "tool": # 如果请求类型是 "tool"
            # --- 工具查询处理 ---
            # 使用请求数据构造一个 ToolQuery 对象
            query = ToolQuery(
                params=request.query_data.params, # 工具调用参数
                operation_type=request.query_data.operation_type # 操作类型（如 call_tool）
            )
            # 调用 execute_request 执行工具请求，并返回结果
            return execute_request(request.agent_name, query)
            
        elif request.query_type == "memory": # 如果请求类型是 "memory"
            # --- 内存查询处理 ---
            # 使用请求数据构造一个 MemoryQuery 对象
            query = MemoryQuery(
                params=request.query_data.params, # 内存操作参数
                operation_type=request.query_data.operation_type # 操作类型（如 read, write, append 等）
            )
            # 调用 execute_request 执行内存请求，并返回结果
            return execute_request(request.agent_name, query)
            
    # --- 异常处理 ---
    except Exception as e: # 捕获处理过程中可能发生的任何异常
        # 抛出 HTTP 500 错误，将异常信息作为响应体返回
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/core/config/update")
async def update_config(request: Request):
    """更新配置和 API 密钥"""
    try:
        data = await request.json()
        logger.info(f"Received config update request: {data}")
        
        # name = data.get("name") # (未使用)
        provider = data.get("provider")
        api_key = data.get("api_key")
        
        if not all([provider, api_key]):
            raise ValueError("缺少必需字段: provider, api_key")
        
        # 更新配置中的 API 密钥
        if api_key:
            if "api_keys" not in config.config:
                config.config["api_keys"] = {}
                
            if provider not in config.config["api_keys"]:
                raise ValueError(f"提供商 {provider} 不受支持") # Provider name check
            
            config.config["api_keys"][provider] = api_key # 使用 backend name 作为 key
            
            
        else:
            raise ValueError("缺少必需字段: api_key")
        
        # 保存配置到文件
        config.save_config()
        
        # 尝试重新初始化 LLM 组件以应用新密钥
        try:
            await refresh_configuration() # 这会触发配置重载和组件重启
            return {"status": "success", "message": "Configuration updated and services restarted"}
        except Exception as e:
            # 如果重启失败，回滚配置
            config.refresh()  # 重新加载原始配置
            raise Exception(f"Failed to restart services with new configuration: {str(e)}")
        
    except Exception as e:
        logger.error(f"Config update failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to update configuration: {str(e)}"
        )

# --- 应用启动入口 ---
# 当直接运行此脚本时 (python -m runtime.launch)
if __name__ == "__main__":
    # 从 config.yaml 获取服务器配置
    server_config = config.get_server_config()
    host = server_config.get("host", "0.0.0.0") # 默认绑定到所有接口
    port = server_config.get("port", 8000)       # 默认端口 8000
    
    # print(f"Starting AIOS server on {host}:{port}") # (注释掉的启动信息)
    # 启动 uvicorn 服务器
    uvicorn.run("runtime.launch:app", host=host, port=port, reload=False) # reload=False 防止在生产中意外重载