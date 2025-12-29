import importlib
import subprocess
import os # Added for path manipulation
import signal # Added to send signals to subprocess

# from cerebrum.llm.communication import Response

from aios.config.config_manager import config

from cerebrum.tool.apis import ToolResponse

from cerebrum.interface import AutoTool

from threading import Lock

class ToolManager:
    def __init__(
        self,
        log_mode: str = "console",  # 日志记录模式，默认为 "console"
    ):
        # 保存日志模式配置
        self.log_mode = log_mode
        # 用于存储工具冲突映射关系的字典
        self.tool_conflict_map = {}
        # 用于保护对 tool_conflict_map 字典进行并发访问的线程锁
        self.tool_conflict_map_lock = Lock()
        # 用于存储 MCP 服务器子进程对象的变量，初始化为 None
        self.mcp_server_process = None # To store the mcp_server subprocess
        # 在初始化 ToolManager 时，自动启动 MCP 服务器
        self._start_mcp_server() # Start mcp_server on initialization
        
    def _start_mcp_server(self):
        """Starts the mcp_server.py script as a background subprocess."""
        # 检查当前 MCP 服务器进程是否不存在 (None) 或者已经结束 (poll() 返回进程退出码)
        if self.mcp_server_process is None or self.mcp_server_process.poll() is not None:
            try:
                # 假设 mcp_server.py 与 manager.py 在同一目录下
                # 获取 MCP 服务器脚本的路径
                mcp_server_script_path = config.get_mcp_server_script_path()
                # 检查脚本文件是否存在
                if not os.path.exists(mcp_server_script_path):
                    print(f"Error: mcp_server.py not found at {mcp_server_script_path}")
                    return

                # 启动服务器进程
                # 使用 Popen 实现非阻塞执行，并允许管理该进程
                self.mcp_server_process = subprocess.Popen(
                    ["python", mcp_server_script_path],  # 要执行的命令和参数
                    stdout=subprocess.PIPE,              # 捕获标准输出
                    stderr=subprocess.PIPE,              # 捕获标准错误
                    text=True                            # 以文本模式处理输出和错误流
                )
                # 打印成功启动的信息，包括进程 ID (PID)
                print(f"MCP Server started with PID: {self.mcp_server_process.pid}")
                # TODO: 添加一种机制来检查服务器是否成功启动（例如，通过检查其输出或健康端点（如果有的话））
            except Exception as e: # 捕获启动过程中可能发生的任何异常
                print(f"Failed to start MCP Server: {e}") # 打印错误信息
                self.mcp_server_process = None            # 重置进程引用
        else:
            # 如果进程已经存在且仍在运行，则打印提示信息
            print("MCP Server is already running.")

    def _stop_mcp_server(self):
        """Stops the mcp_server subprocess if it is running."""
        if self.mcp_server_process and self.mcp_server_process.poll() is None:
            print(f"Stopping MCP Server with PID: {self.mcp_server_process.pid}...")
            try:
                # Terminate the process gracefully
                self.mcp_server_process.terminate()
                # Wait for a bit for the process to terminate
                self.mcp_server_process.wait(timeout=5)
                print("MCP Server terminated.")
            except subprocess.TimeoutExpired:
                print("MCP Server did not terminate in time, killing it.")
                self.mcp_server_process.kill()
                self.mcp_server_process.wait()
                print("MCP Server killed.")
            except Exception as e:
                print(f"Error stopping MCP Server: {e}")
            finally:
                self.mcp_server_process = None
        else:
            print("MCP Server is not running or already stopped.")
            
    def cleanup(self):
        """Cleanup resources, including stopping the mcp_server."""
        print("Cleaning up ToolManager...")
        self._stop_mcp_server()
        
    def address_request(self, syscall) -> None:
        tool_calls = syscall.query.tool_calls

        if tool_calls == None or len(tool_calls) == 0:
            return ToolResponse(
                response_message=f"There is no tool to call",
                finished=False
            )
        # breakpoint()
        try:
            for tool_call in tool_calls:
                tool_org_and_name, tool_params = (
                    tool_call["name"],
                    tool_call["parameters"],
                )
                # org, tool_name = tool_org_and_name.split("/")
                with self.tool_conflict_map_lock:
                    if tool_org_and_name not in self.tool_conflict_map.keys():
                        self.tool_conflict_map[tool_org_and_name] = 1
                        tool = self.load_tool_instance(tool_org_and_name)

                        # tool = tool_class()
                        tool_result = tool.run(params=tool_params)

                        self.tool_conflict_map.pop(tool_org_and_name)
                        
                        return ToolResponse(
                            response_message=tool_result,
                            finished=True
                        )
                    
        except Exception as e:
            return ToolResponse(
                response_message=f"Tool calling error: {e}",
                finished=False
            )

    def load_tool_instance(self, tool_org_and_name):
        tool_instance = AutoTool.from_preloaded(tool_org_and_name)
        return tool_instance
