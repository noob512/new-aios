from concurrent.futures import ThreadPoolExecutor, Future
from random import randint
from typing import Any, Tuple, Callable, Dict
from aios.syscall.syscall import useSysCall
from aios.hooks.types.agent import AgentSubmitDeclaration, FactoryParams
from aios.hooks.utils.validate import validate
from aios.hooks.stores import queue as QueueStore, processes as ProcessStore

# from aios.hooks.utils import generate_random_string
from cerebrum.manager.agent import AgentManager

ids = []

# 使用 validate 装饰器验证传入的 params 是否符合 FactoryParams 模型定义
@validate(FactoryParams)
def useFactory(
    params: FactoryParams, # 工厂参数，包含线程池最大工作数等配置
) -> Tuple[Callable[[AgentSubmitDeclaration], int], Callable[[str], Dict[str, Any]]]: # 返回一个包含提交代理函数和等待执行函数的元组
    # 创建一个线程池执行器，最大工作线程数由 params.max_workers 指定
    thread_pool = ThreadPoolExecutor(max_workers=params.max_workers)
    # 创建一个 AgentManager 实例，用于下载和加载代理
    manager = AgentManager('https://app.aios.foundation')

    # 调用 useSysCall 函数获取发送系统调用的函数 (send_request) 和另一个返回值 (未使用)
    send_request, _ = useSysCall()

    # 使用 validate 装饰器验证传入的 declaration_params 是否符合 AgentSubmitDeclaration 模型定义
    @validate(AgentSubmitDeclaration)
    def submitAgent(declaration_params: AgentSubmitDeclaration) -> int: # 提交代理的内部函数，返回一个整数进程ID
        """
        提交一个代理以供执行并返回一个唯一的进程 ID。

        参数:
            declaration_params (AgentSubmitDeclaration): 用于声明代理提交的参数。

        返回:
            int: 提交的代理的唯一进程 ID。
        """
        # 定义一个在后台线程中运行的函数，用于实际执行代理
        def run_agent(agent_name: str, task): # agent_name: 代理名称, task: 要执行的任务
            # is_local = False # 注释掉的变量，可能用于判断代理是否为本地代理
            # if agent_name.count('/') >= 3: # 注释掉的逻辑，可能用于判断代理是否为本地代理
            #     is_local = True
            
            try:
                # 尝试从远程仓库下载代理
                # 将 agent_name 分割为 author, name, version (version 似乎未使用，可能在 download_agent 内部处理)
                author, name, version = manager.download_agent(
                    author=agent_name.split('/')[0], # 获取作者名
                    name=agent_name.split('/')[1]    # 获取代理名
                )
                # 加载代理的类定义和配置
                agent_class, config = manager.load_agent(author, name, version)
                

            except:
                # 如果下载或加载失败，抛出异常
                raise Exception("Agent not found")
            #     is_local = True # 注释掉的逻辑
                
            # if is_local: # 注释掉的逻辑，用于处理本地代理
            # else:        # 注释掉的逻辑，用于处理远程代理
            #     agent_class, config = manager.load_agent(author, name, version)

            # 使用加载的代理类创建代理实例
            agent = agent_class(agent_name)

            # agent.send_request = send_request # 注释掉的代码，可能用于给代理实例设置发送请求的方法

            # 运行代理并返回结果
            return agent.run(task)
        
        # print(declaration_params.agent_name, declaration_params.task_input) # 注释掉的调试打印

        # 将 run_agent 函数提交到线程池执行，并传入代理名称和任务输入
        # 返回一个 Future 对象，代表正在执行的代理任务
        _submitted_agent: Future = thread_pool.submit(
            run_agent,
            declaration_params.agent_name,      # 代理名称
            declaration_params.task_input,      # 任务输入
        )

        # 生成一个唯一的进程ID (在 100000 到 999999 之间)
        process_id = randint(100000, 999999)
        # 如果生成的ID已存在，则重新生成，直到找到一个唯一的ID
        while process_id in ids:
            process_id = randint(100000, 999999)

        # 将 Future 对象和生成的进程ID添加到进程存储中
        ProcessStore.addProcess(_submitted_agent, process_id)

        # print(ProcessStore.AGENT_PROCESSES) # 注释掉的调试打印

        # 返回生成的进程ID
        return process_id

    # 定义一个函数，用于等待指定进程ID的代理执行完成并获取结果
    def awaitAgentExecution(process_id: str) -> Dict[str, Any]: # process_id: 要等待的进程ID, 返回执行结果字典
        """
        等待代理执行完成并返回结果。

        参数:
            process_id (str): 要等待的进程的 ID。

        返回:
            dict: 代理执行的结果。

        异常:
            ValueError: 如果未找到进程 ID。
        """

        # 从进程存储中根据进程ID获取对应的 Future 对象
        future = ProcessStore.AGENT_PROCESSES.get(process_id)
        
        # 如果找不到对应的 Future 对象，说明进程ID无效，抛出 ValueError
        if not future:
            raise ValueError(f"Process with ID '{process_id}' not found.")
            
        # 检查 Future 对象是否已完成执行
        if future.done():
            # 如果已完成，尝试获取执行结果
            try:
                result = future.result()
                print(f"Execution completed for process {process_id}: {result}") # 打印完成信息
                return result # 返回执行结果
            except Exception as e: # 如果执行过程中抛出异常，捕获并处理
                print(f"Execution failed for process {process_id}: {str(e)}") # 打印失败信息
                raise e # 重新抛出异常
        else:
            # 如果 Future 对象尚未完成，则返回 None，表示进程仍在运行
            return None
        

    # 返回提交代理的函数和等待执行的函数
    return submitAgent, awaitAgentExecution

# @validate(FactoryParams)
# def useFactory(
#     params: FactoryParams,
# ) -> Tuple[Callable[[AgentSubmitDeclaration], int], Callable[[str], Dict[str, Any]]]:
#     """
#     Initializes the agent factory and returns functions to submit agents and await their execution.

#     Args:
#         params (FactoryParams): Parameters required to initialize the agent factory.

#     Returns:
#         Tuple: A tuple containing the submitAgent and awaitAgentExecution functions.
#     """
#     agent_factory = AgentFactory(
#         agent_log_mode=params.log_mode,
#     )

#     thread_pool = ThreadPoolExecutor(max_workers=params.max_workers)

#     @validate(AgentSubmitDeclaration)
#     def submitAgent(declaration_params: AgentSubmitDeclaration) -> int:
#         """
#         Submits an agent for execution and returns a unique process ID.

#         Args:
#             declaration_params (AgentSubmitDeclaration): Parameters to declare the agent submission.

#         Returns:
#             int: A unique process ID for the submitted agent.
#         """
#         print(declaration_params.agent_name)

#         _submitted_agent: Future = thread_pool.submit(
#             agent_factory.run_agent,
#             declaration_params.agent_name,
#             declaration_params.task_input,
#         )

#         # Generate a unique process ID
#         random_code = randint(100000, 999999)
#         while random_code in ids:
#             random_code = randint(100000, 999999)

#         ProcessStore.addProcess(_submitted_agent, random_code)

#         print(ProcessStore.AGENT_PROCESSES)

#         return random_code

#     def awaitAgentExecution(process_id: str) -> Dict[str, Any]:
#         """
#         Waits for the agent execution to complete and returns the result.

#         Args:
#             process_id (str): The ID of the process to await.

#         Returns:
#             dict: The result of the agent execution.

#         Raises:
#             ValueError: If the process ID is not found.
#         """

#         future = ProcessStore.AGENT_PROCESSES.get(process_id)

#         print(future)

#         if future:
#             return future.result()
#         else:
#             raise ValueError(f"Process with ID '{process_id}' not found.")
        

#     return submitAgent, awaitAgentExecution
