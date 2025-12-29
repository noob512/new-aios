from typing import Any, Tuple, Callable, Dict
from random import randint

from aios.hooks.types.scheduler import (
    # AgentSubmitDeclaration,
    # FactoryParams,
    # LLMParams,
    SchedulerParams,
    # LLMRequestQueue,
    # QueueGetMessage,
    # QueueAddMessage,
    # QueueCheckEmpty,
)

from aios.hooks.types.llm import LLMRequestQueue
from aios.hooks.types.memory import MemoryRequestQueue
from aios.hooks.types.storage import StorageRequestQueue
from aios.hooks.types.tool import ToolRequestQueue

from contextlib import contextmanager

from aios.hooks.utils.validate import validate
from aios.hooks.stores import queue as QueueStore, processes as ProcessStore
from aios.scheduler.fifo_scheduler import FIFOScheduler
from aios.scheduler.rr_scheduler import RRScheduler


@validate(SchedulerParams)
def useFIFOScheduler(
    params: SchedulerParams,
):
    """
    Initialize and return a scheduler with start and stop functions.

    Args:
        params (SchedulerParams): Parameters required for the scheduler.

    """
    if params.get_llm_syscall is None:
        from aios.hooks.stores._global import global_llm_req_queue_get_message
        params.get_llm_syscall = global_llm_req_queue_get_message
        
    if params.get_memory_syscall is None:
        from aios.hooks.stores._global import global_memory_req_queue_get_message
        params.get_memory_syscall = global_memory_req_queue_get_message
        
    if params.get_storage_syscall is None:
        from aios.hooks.stores._global import global_storage_req_queue_get_message
        params.get_storage_syscall = global_storage_req_queue_get_message
        
    if params.get_tool_syscall is None:
        from aios.hooks.stores._global import global_tool_req_queue_get_message
        params.get_tool_syscall = global_tool_req_queue_get_message
    
    # if params.llm_request_queue is None:
    #     params.llm_request_queue = LLMRequestQueue
        
    # if params.memory_request_queue is None:
    #     params.memory_request_queue = MemoryRequestQueue
        
    # if params.storage_request_queue is None:
    #     params.storage_request_queue = StorageRequestQueue
        
    # if params.tool_request_queue is None:
    #     params.tool_request_queue = ToolRequestQueue
    
    scheduler = FIFOScheduler(**params.model_dump())

    # Function to start the scheduler
    def startScheduler():
        scheduler.start()

    # Function to stop the scheduler
    def stopScheduler():
        scheduler.stop()

    return startScheduler, stopScheduler


@contextmanager
@validate(SchedulerParams)
def fifo_scheduler(params: SchedulerParams):
    """
    A context manager that starts and stops a FIFO scheduler.

    Args:
        params (SchedulerParams): The parameters for the scheduler.
    """
    # if params.get_llm_syscall is None:
    #     from aios.hooks.stores._global import global_llm_req_queue_get_message
    #     params.get_llm_syscall = global_llm_req_queue_get_message

    # if params.get_memory_syscall is None:
    #     from aios.hooks.stores._global import global_memory_req_queue_get_message
    #     params.get_memory_syscall = global_memory_req_queue_get_message
    
    # if params.get_storage_syscall is None:
    #     from aios.hooks.stores._global import global_storage_req_queue_get_message
    #     params.get_storage_syscall = global_storage_req_queue_get_message
        
    # if params.get_tool_syscall is None:
    #     from aios.hooks.stores._global import global_tool_req_queue_get_message
    #     params.get_tool_syscall = global_tool_req_queue_get_message
    
    if params.llm_request_queue is None:
        params.llm_request_queue = LLMRequestQueue
        
    if params.memory_request_queue is None:
        params.memory_request_queue = MemoryRequestQueue
        
    if params.storage_request_queue is None:
        params.storage_request_queue = StorageRequestQueue
        
    if params.tool_request_queue is None:
        params.tool_request_queue = ToolRequestQueue
    
    scheduler = FIFOScheduler(**params.model_dump())

    scheduler.start()
    yield
    scheduler.stop()

# 使用 validate 装饰器，确保传入的参数 params 符合 SchedulerParams 模型的定义
@validate(SchedulerParams)
def fifo_scheduler_nonblock(params: SchedulerParams):
    """
    一个上下文管理器，用于启动和停止 FIFO 调度器。

    参数:
        params (SchedulerParams): 调度器的参数。
    """
    # 检查 params 中的 get_llm_syscall 是否为 None
    if params.get_llm_syscall is None:
        # 如果为 None，则从 aios.hooks.stores._global 模块中导入全局的 LLM 请求队列获取消息函数
        from aios.hooks.stores._global import global_llm_req_queue_get_message
        # 将导入的函数赋值给 params 的 get_llm_syscall 属性
        params.get_llm_syscall = global_llm_req_queue_get_message

    # 检查 params 中的 get_memory_syscall 是否为 None
    if params.get_memory_syscall is None:
        # 如果为 None，则从 aios.hooks.stores._global 模块中导入全局的内存请求队列获取消息函数
        from aios.hooks.stores._global import global_memory_req_queue_get_message
        # 将导入的函数赋值给 params 的 get_memory_syscall 属性
        params.get_memory_syscall = global_memory_req_queue_get_message
    
    # 检查 params 中的 get_storage_syscall 是否为 None
    if params.get_storage_syscall is None:
        # 如果为 None，则从 aios.hooks.stores._global 模块中导入全局的存储请求队列获取消息函数
        from aios.hooks.stores._global import global_storage_req_queue_get_message
        # 将导入的函数赋值给 params 的 get_storage_syscall 属性
        params.get_storage_syscall = global_storage_req_queue_get_message
        
    # 检查 params 中的 get_tool_syscall 是否为 None
    if params.get_tool_syscall is None:
        # 如果为 None，则从 aios.hooks.stores._global 模块中导入全局的工具请求队列获取消息函数
        from aios.hooks.stores._global import global_tool_req_queue_get_message
        # 将导入的函数赋值给 params 的 get_tool_syscall 属性
        params.get_tool_syscall = global_tool_req_queue_get_message
    
    # 以下代码块被注释掉了
    # 它的原意是检查 params 中的请求队列是否为 None，如果为 None 则赋值为对应的类
    # 但目前这些行没有执行
    # if params.llm_request_queue is None:
    #     params.llm_request_queue = LLMRequestQueue
        
    # if params.memory_request_queue is None:
    #     params.memory_request_queue = MemoryRequestQueue
        
    # if params.storage_request_queue is None:
    #     params.storage_request_queue = StorageRequestQueue
        
    # if params.tool_request_queue is None:
    #     params.tool_request_queue = ToolRequestQueue
    
    # 使用传入的 params 参数（经过上面的处理后）创建一个 FIFOScheduler 实例
    # model_dump() 方法将 params 对象转换为字典，然后解包传入 FIFOScheduler 构造函数
    scheduler = FIFOScheduler(**params.model_dump())

    # 返回创建的调度器实例
    return scheduler

@validate(SchedulerParams)
def rr_scheduler_nonblock(params: SchedulerParams):
    """
    一个上下文管理器，用于启动和停止一个轮询 (Round-Robin) 调度器。

    该函数检查传入的 `SchedulerParams` 对象中的各个请求获取函数（如 `get_llm_syscall`）是否为 None。
    如果为 None，则从全局存储中导入并设置相应的默认获取函数。
    最后，它使用这些参数创建一个 `RRScheduler` 实例并返回它。

    Args:
        params (SchedulerParams): 包含调度器配置参数的对象。

    Returns:
        RRScheduler: 初始化后的轮询调度器实例。
    """
    # 如果 LLM 系统调用获取函数未设置，则从全局存储中导入默认函数并赋值
    if params.get_llm_syscall is None:
        from aios.hooks.stores._global import global_llm_req_queue_get_message
        params.get_llm_syscall = global_llm_req_queue_get_message

    # 如果 Memory 系统调用获取函数未设置，则从全局存储中导入默认函数并赋值
    if params.get_memory_syscall is None:
        from aios.hooks.stores._global import global_memory_req_queue_get_message
        params.get_memory_syscall = global_memory_req_queue_get_message
    
    # 如果 Storage 系统调用获取函数未设置，则从全局存储中导入默认函数并赋值
    if params.get_storage_syscall is None:
        from aios.hooks.stores._global import global_storage_req_queue_get_message
        params.get_storage_syscall = global_storage_req_queue_get_message
        
    # 如果 Tool 系统调用获取函数未设置，则从全局存储中导入默认函数并赋值
    if params.get_tool_syscall is None:
        from aios.hooks.stores._global import global_tool_req_queue_get_message
        params.get_tool_syscall = global_tool_req_queue_get_message
    
    # （注释掉的代码）：这部分代码原本可能用于检查并设置请求队列对象
    # if params.llm_request_queue is None:
    #     params.llm_request_queue = LLMRequestQueue
    # ...
        
    # 使用解包后的 params 参数创建 RRScheduler 实例
    # params.model_dump() 可能是 pydantic 模型的方法，用于将其转换为字典
    scheduler = RRScheduler(**params.model_dump())

    # 返回创建好的调度器实例
    return scheduler