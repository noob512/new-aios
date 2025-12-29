# This implements a (mostly) FIFO task queue using threads and queue, in a
# similar fashion to the round robin scheduler. However, the timeout is 1 second
# instead of 0.05 seconds.

from aios.hooks.types.llm import LLMRequestQueueGetMessage
from aios.hooks.types.memory import MemoryRequestQueueGetMessage
from aios.hooks.types.tool import ToolRequestQueueGetMessage
from aios.hooks.types.storage import StorageRequestQueueGetMessage
# from aios.hooks.types.llm import LLMRequestQueue
# from aios.hooks.types.memory import MemoryRequestQueue
# from aios.hooks.types.tool import ToolRequestQueue
# from aios.hooks.types.storage import StorageRequestQueue


from aios.memory.manager import MemoryManager
from aios.storage.storage import StorageManager
from aios.llm_core.adapter import LLMAdapter
from aios.tool.manager import ToolManager

from .base import BaseScheduler

from queue import Empty

import traceback
import time
import logging
from typing import Optional, Any, Dict, List

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FIFOScheduler(BaseScheduler):
    """
    FIFO (先进先出) 任务调度器实现。
    
    该调度器按任务到达的顺序处理任务。
    LLM 任务根据时间间隔进行批处理。其他任务（Memory, Storage, Tool）
    在到达时单独处理。
    
    示例:
        ```python
        scheduler = FIFOScheduler(
            llm=llm_adapter,
            memory_manager=memory_mgr,
            storage_manager=storage_mgr,
            tool_manager=tool_mgr,
            log_mode="console",
            get_llm_syscall=llm_queue.get,
            get_memory_syscall=memory_queue.get,
            get_storage_syscall=storage_queue.get,
            get_tool_syscall=tool_queue.get,
            batch_interval=0.1  # 每 100ms 处理一次 LLM 请求
        )
        scheduler.start()
        ```
    """

    def __init__(
        self,
        llm: LLMAdapter,                    # LLM 适配器实例，用于处理 LLM 相关请求
        memory_manager: MemoryManager,      # 内存管理器实例，用于处理内存相关请求
        storage_manager: StorageManager,    # 存储管理器实例，用于处理存储相关请求
        tool_manager: ToolManager,          # 工具管理器实例，用于处理工具相关请求
        log_mode: str,                      # 日志记录模式 (例如 "console", "file")
        get_llm_syscall: LLMRequestQueueGetMessage,      # 用于从 LLM 请求队列获取消息的函数
        get_memory_syscall: MemoryRequestQueueGetMessage, # 用于从内存请求队列获取消息的函数
        get_storage_syscall: StorageRequestQueueGetMessage, # 用于从存储请求队列获取消息的函数
        get_tool_syscall: ToolRequestQueueGetMessage,     # 用于从工具请求队列获取消息的函数
        batch_interval: float = 1.0,       # LLM 请求的批处理时间间隔（秒），默认为 1.0 秒
    ):
        """
        初始化 FIFO 调度器。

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
            batch_interval: 批处理 LLM 请求的时间间隔（秒）。默认为 0.1。
        """
        # 调用父类 BaseScheduler 的构造函数，传入所有必要的组件和 syscall 函数
        super().__init__(
            llm,
            memory_manager,
            storage_manager,
            tool_manager,
            log_mode,
            get_llm_syscall,
            get_memory_syscall,
            get_storage_syscall,
            get_tool_syscall,
        )
        # 保存批处理时间间隔
        self.batch_interval = batch_interval
        
    def _execute_syscall(
        self, 
        syscall: Any,
        executor: Any,
        syscall_type: str
    ) -> Optional[Dict[str, Any]]:
        """
        执行一个系统调用，并进行适当的状态跟踪和错误处理。

        该函数负责设置系统调用的状态为 "executing"，记录日志，
        调用指定的执行器来处理该调用，获取响应，更新系统调用对象
        的状态和响应数据，并在最后设置完成状态和时间。

        参数:
            syscall: 要执行的系统调用对象。
            executor: 一个可调用对象（通常是函数），用于实际执行系统调用。
            syscall_type: 一个字符串，表示系统调用的类型（如 "LLM", "Storage"），用于日志记录。

        返回:
            Optional[Dict[str, Any]]: 系统调用执行后的响应数据，如果执行出错则返回 None。

        示例:
            ```python
            response = scheduler._execute_syscall(
                llm_syscall,
                self.llm.execute_llm_syscall,
                "LLM"
            )
            ```
        """
        try:
            # 设置系统调用对象的状态为 "executing"，表示正在执行中
            syscall.set_status("executing")
            # 记录日志，表示某个智能体开始执行特定类型的系统调用
            self.logger.log(
                f"{syscall.agent_name} is executing {syscall_type} syscall.\n",
                "executing"
            )
            # 为系统调用对象设置其开始执行的时间戳
            syscall.set_start_time(time.time())

            # 调用传入的 executor 函数来执行具体的系统调用
            # 该函数通常会返回一个响应对象或字典
            response = executor(syscall)
            # 将执行得到的响应数据设置到系统调用对象中
            syscall.set_response(response)

            # 设置系统调用对象的事件标志，通知等待此调用完成的其他线程
            syscall.event.set()
            # 更新系统调用对象的状态为 "done"，表示执行完成
            syscall.set_status("done")
            # 设置系统调用对象的执行结束时间戳
            syscall.set_end_time(time.time())

            # 记录日志，表示某个智能体的特定类型系统调用已成功完成
            self.logger.log(
                f"Completed {syscall_type} syscall for {syscall.agent_name}. "
                f"Thread ID: {syscall.get_pid()}\n",
                "done"
            )
            
            # 返回执行结果
            return response

        except Exception as e:
            # 如果在执行过程中发生任何异常，记录错误日志
            logger.error(f"Error executing {syscall_type} syscall: {str(e)}")
            # 打印完整的堆栈跟踪信息以供调试
            traceback.print_exc()
            # 发生错误时返回 None
            return None


    def _execute_batch_syscalls(
            self,
            batch: List[Any],
            executor: Any,
            syscall_type: str
        ) -> None:
            """
            执行一批系统调用，并进行适当的状态跟踪和错误处理。

            该函数负责设置批次中每个系统调用的状态和开始时间，
            然后调用指定的执行器来处理整个批次，并记录执行过程和结果。
            它还处理执行过程中的潜在错误。

            参数:
                batch: 一个包含待执行系统调用对象的列表。
                executor: 一个可调用对象（通常是函数），用于实际执行批次中的系统调用。
                syscall_type: 一个字符串，表示系统调用的类型（如 "LLM", "Storage"），用于日志记录。
            """
            # 如果传入的批次为空，则直接返回，无需执行任何操作
            if not batch:
                return

            # 记录批次开始执行的时间点
            start_time = time.time()
            # 遍历批次中的每个系统调用对象
            for syscall in batch:
                try:
                    # 设置系统调用的状态为 "executing"，表示正在执行
                    syscall.set_status("executing")
                    
                    # 记录日志，表示某个智能体的批量系统调用正在准备中
                    logger.info(f"{syscall.agent_name} preparing batched {syscall_type} syscall.")
                    # 为该系统调用对象设置其开始执行的时间
                    syscall.set_start_time(start_time)
                except Exception as e:
                    # 如果在准备阶段（设置状态、时间等）发生错误，记录错误日志，并跳过该次循环，处理下一个系统调用
                    logger.error(f"Error preparing syscall {getattr(syscall, 'agent_name', 'unknown')} for batch execution: {str(e)}")
                    continue

            # （注：此处的 if not batch 逻辑似乎永远不会执行，因为 batch 在函数开头已检查过，且循环内部没有修改 batch 的长度）
            if not batch:
                # 记录警告日志，表示准备后批次为空，跳过执行
                logger.warning(f"Empty batch after preparation for {syscall_type}, skipping execution.")
                return

            # self.logger.log(
            #     f"Executing batch of {len(batch)} {syscall_type} syscalls.\n",
            #     "executing_batch"
            # )
            # 记录信息日志，表示即将执行一个包含 N 个特定类型系统调用的批次
            logger.info(f"Executing batch of {len(batch)} {syscall_type} syscalls.")

            try:
                # 调用传入的 executor 函数来执行整个批次的系统调用
                # 通常，executor 会返回一个包含每个调用结果的响应列表
                responses = executor(batch)

                # 遍历执行完成后的批次，记录每个系统调用的完成日志
                for i, syscall in enumerate(batch):
                    logger.info(f"Completed batched {syscall_type} syscall for {syscall.agent_name}. "
                        f"Thread ID: {syscall.get_pid()}\n")


            except Exception as e:
                # 如果在执行批次过程中发生错误，记录错误日志，并打印完整的堆栈跟踪信息
                logger.error(f"Error executing {syscall_type} syscall batch: {str(e)}")
                traceback.print_exc()


    def process_llm_requests(self) -> None:
        """
        根据 batch_interval 时间间隔，从队列中批量处理 LLM 请求。

        该方法在一个无限循环中运行（只要调度器处于活跃状态），
        定期（由 self.batch_interval 控制）从 LLM 请求队列中拉取一批请求，
        然后将这批请求作为一个整体传递给 LLM 执行器进行处理。

        Example:
            ```python
            # Collects LLM requests for 0.1 seconds (default) then processes them:
            # Batch = [
            #   {"messages": [{"role": "user", "content": "Hello"}]},
            #   {"messages": [{"role": "user", "content": "World"}]}
            # ]
            # Calls self.llm.execute_batch_llm_syscall(Batch)
            ```
        """
        # 持续运行，直到调度器的 active 标志被设置为 False
        while self.active:
            # 等待一个批次间隔时间，用于累积请求
            time.sleep(self.batch_interval)

            # 初始化一个空列表，用于存放当前批次的所有 LLM 系统调用请求
            batch = []
            # 循环从队列中取出请求，直到队列为空
            while True:
                try:
                    # 尝试从 LLM 请求队列中获取一个系统调用对象
                    llm_syscall = self.get_llm_syscall()
                    # 将获取到的系统调用对象添加到当前批次列表中
                    batch.append(llm_syscall)
                except Empty:
                    # 如果队列为空（抛出 Empty 异常），则结束当前批次的收集
                    # print(f"Queue empty, finishing batch collection with {len(batch)} items.")
                    break

            # 如果当前批次不为空（即收集到了至少一个请求）
            if batch:
                # 调用内部方法执行整个批次的系统调用
                # 传入批次数据、对应的执行函数（LLM 批量执行方法）和类型标识（"LLM"）
                self._execute_batch_syscalls(batch, self.llm.execute_llm_syscalls, "LLM")

    def process_memory_requests(self) -> None:
        """
        Process Memory requests from the queue.
        
        Example:
            ```python
            scheduler.process_memory_requests()
            # Processes Memory requests like:
            # {
            #     "operation": "store",
            #     "data": {"key": "value"}
            # }
            ```
        """
        while self.active:
            try:
                memory_syscall = self.get_memory_syscall()
                self._execute_syscall(
                    memory_syscall,
                    self.memory_manager.address_request,
                    "Memory"
                )
            except Empty:
                pass

    def process_storage_requests(self) -> None:
        """
        从队列中处理 Storage 请求。

        该方法在一个无限循环中运行（只要调度器处于活跃状态），
        持续地从 Storage 请求队列中取出请求，然后调用内部方法
        来执行这些请求。它使用非阻塞方式获取请求，如果队列为空，
        则捕获 Empty 异常并继续下一次循环。

        Example:
            ```python
            scheduler.process_storage_requests()
            # Processes Storage requests like:
            # {
            #     "operation": "write",
            #     "path": "/tmp/file.txt",
            #     "content": "Hello, World!"
            # }
            ```
        """
        # 持续运行，直到调度器的 active 标志被设置为 False
        while self.active:
            try:
                # 尝试从 Storage 请求队列中获取一个系统调用对象
                # 如果队列为空，则会抛出 Empty 异常
                storage_syscall = self.get_storage_syscall()
                # 调用内部的通用执行方法来处理这个 Storage 系统调用
                # 传入系统调用对象、对应的执行函数（self.storage_manager.address_request）和类型标识（"Storage"）
                self._execute_syscall(
                    storage_syscall,
                    self.storage_manager.address_request, # 执行函数，处理具体的存储操作
                    "Storage"                             # 系统调用类型，用于日志等
                )
            except Empty:
                # 如果队列为空（抛出 Empty 异常），则捕获它，不执行任何操作，然后继续循环
                # 这使得线程不会因为队列为空而阻塞，而是继续检查 self.active 和尝试获取新请求
                pass

    def process_tool_requests(self) -> None:
        """
        Process Tool requests from the queue.
        
        Example:
            ```python
            scheduler.process_tool_requests()
            # Processes Tool requests like:
            # {
            #     "name": "calculator",
            #     "arguments": {
            #         "operation": "add",
            #         "numbers": [1, 2]
            #     }
            # }
            ```
        """
        while self.active:
            try:
                tool_syscall = self.get_tool_syscall()
                self._execute_syscall(
                    tool_syscall,
                    self.tool_manager.address_request,
                    "Tool"
                )
            except Empty:
                pass

    def start(self) -> None:
        """
        启动所有请求处理线程。

        该方法将调度器的状态设置为活跃，并启动一组后台线程，
        每个线程负责监听和处理特定类型的请求队列（如 LLM、Memory、Storage、Tool）。

        Example:
            ```python
            scheduler = FIFOScheduler(...)
            scheduler.start()
            # Starts processing all types of requests
            ```
        """
        # 将调度器的活跃状态标志设置为 True，表示调度器已启动
        self.active = True
        # 调用内部方法，传入一个包含所有请求处理方法的列表，启动对应的处理线程
        self.start_processing_threads([
            self.process_llm_requests,      # LLM 请求处理函数
            self.process_memory_requests,   # Memory 请求处理函数
            self.process_storage_requests,  # Storage 请求处理函数
            self.process_tool_requests      # Tool 请求处理函数
        ])
    def stop(self) -> None:
        """
        Stop all request processing threads.
        
        Example:
            ```python
            scheduler.stop()
            # Stops all processing threads gracefully
            ```
        """
        self.active = False
        self.stop_processing_threads()
