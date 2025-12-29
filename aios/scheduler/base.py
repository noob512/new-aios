from abc import ABC, abstractmethod
from threading import Thread
from typing import List, Callable, Dict, Any
import logging

from aios.hooks.types.llm import LLMRequestQueueGetMessage
from aios.hooks.types.memory import MemoryRequestQueueGetMessage
from aios.hooks.types.tool import ToolRequestQueueGetMessage
from aios.hooks.types.storage import StorageRequestQueueGetMessage
from aios.utils.logger import SchedulerLogger
from aios.memory.manager import MemoryManager
from aios.storage.storage import StorageManager
from aios.llm_core.adapter import LLMAdapter
from aios.tool.manager import ToolManager

# 导入抽象基类模块
from abc import ABC, abstractmethod
# 假设这些是自定义类型或类
from typing import Dict
from threading import Thread

class BaseScheduler(ABC):
    """
    系统中所有调度器的抽象基类。
    
    该类定义了所有调度器必须实现的通用接口和功能，
    包括请求处理和线程管理。
    
    示例:
        ```python
        class MyScheduler(BaseScheduler):
            def _process_llm_requests(self):
                # 实现
                pass
                
            def _process_memory_requests(self):
                # 实现
                pass
                
            # ... 其他必需的方法
        ```
    """
    
    def __init__(
        self,
        llm: LLMAdapter,                    # LLM 适配器实例
        memory_manager: MemoryManager,      # 内存管理器实例
        storage_manager: StorageManager,    # 存储管理器实例
        tool_manager: ToolManager,          # 工具管理器实例
        log_mode: str,                      # 日志记录模式 (例如 "console", "file")
        get_llm_syscall: LLMRequestQueueGetMessage,      # 从 LLM 队列获取消息的函数
        get_memory_syscall: MemoryRequestQueueGetMessage, # 从内存队列获取消息的函数
        get_storage_syscall: StorageRequestQueueGetMessage, # 从存储队列获取消息的函数
        get_tool_syscall: ToolRequestQueueGetMessage,     # 从工具队列获取消息的函数
    ):
        """
        初始化基础调度器。

        参数:
            llm: LLM 适配器实例
            memory_manager: 内存管理实例
            storage_manager: 存储管理实例
            tool_manager: 工具管理实例
            log_mode: 日志模式配置
            get_llm_syscall: 获取 LLM 系统调用的函数
            get_memory_syscall: 获取 Memory 系统调用的函数
            get_storage_syscall: 获取 Storage 系统调用的函数
            get_tool_syscall: 获取 Tool 系统调用的函数
        """
        # 将传入的组件实例保存为对象属性
        self.llm = llm
        self.memory_manager = memory_manager
        self.storage_manager = storage_manager
        self.tool_manager = tool_manager
        
        # 将传入的 syscall 函数保存为对象属性，用于后续从队列获取请求
        self.get_llm_syscall = get_llm_syscall
        self.get_memory_syscall = get_memory_syscall
        self.get_storage_syscall = get_storage_syscall
        self.get_tool_syscall = get_tool_syscall
        
        # 用于标记调度器是否处于活动状态
        self.active = False
        # 保存日志模式配置
        self.log_mode = log_mode
        # 调用私有方法设置日志记录器
        self.logger = self._setup_logger()
        
        # 用于存储处理不同类型请求的线程，键为线程标识，值为 Thread 对象
        self.processing_threads: Dict[str, Thread] = {}

    def _setup_logger(self) -> SchedulerLogger:
        """
        Set up the scheduler's logger.
        
        Returns:
            Configured SchedulerLogger instance
        """
        return SchedulerLogger(self.__class__.__name__, self.log_mode)

    def start_processing_threads(self, processors: List[Callable]) -> None:
        """
        为不同的请求类型启动处理线程。

        该方法遍历传入的处理器函数列表，为每个函数创建一个独立的后台线程，
        并启动这些线程来并发处理不同类型的请求。

        参数:
            processors: 一个包含处理器函数的列表，这些函数将在各自的线程中被调用

        示例:
            ```python
            scheduler.start_processing_threads([
                self.process_llm_requests,
                self.process_memory_requests
            ])
            ```
        """
        # 遍历传入的处理器函数列表
        for processor in processors:
            # 获取处理器函数的名称，用于命名线程
            thread_name = processor.__name__
            # 创建一个新的线程，目标函数是当前的处理器函数
            thread = Thread(target=processor, name=thread_name)
            # 将创建的线程对象存储到实例变量的字典中，方便后续管理（如停止）
            self.processing_threads[thread_name] = thread
            # 启动线程，开始执行处理器函数
            thread.start()

    def stop_processing_threads(self) -> None:
        """
        Stop all processing threads gracefully.
        
        Example:
            ```python
            scheduler.stop_processing_threads()
            ```
        """
        for thread in self.processing_threads.values():
            thread.join()
        self.processing_threads.clear()

    @abstractmethod
    def process_llm_requests(self) -> None:
        """Process LLM requests from the queue."""
        pass
    
    @abstractmethod
    def process_memory_requests(self) -> None:
        """Process Memory requests from the queue."""
        pass
    
    @abstractmethod
    def process_storage_requests(self) -> None:
        """Process Storage requests from the queue."""
        pass

    @abstractmethod
    def process_tool_requests(self) -> None:
        """Process Tool requests from the queue."""
        pass
    
    @abstractmethod
    def start(self) -> None:
        """Start the scheduler."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stop the scheduler."""
        pass
