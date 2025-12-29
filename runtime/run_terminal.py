from prompt_toolkit import PromptSession
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.table import Table
from rich.syntax import Syntax
from rich.panel import Panel
from rich.text import Text
import os
import shutil
from datetime import datetime
import sys
import requests
import json
from typing_extensions import Literal
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from enum import Enum


from cerebrum.config.config_manager import config

from list_agents import get_offline_agents, get_online_agents

from cerebrum.storage.apis import StorageQuery, StorageResponse, mount, retrieve_file, create_file, create_dir, write_file, rollback_file, share_file

from cerebrum.llm.apis import LLMQuery, LLMResponse, llm_call_tool, llm_chat, llm_operate_file

class AIOSTerminal:
    def __init__(self):
        self.console = Console()
        
        self.style = Style.from_dict({
            'prompt': '#00ff00 bold',  
            'path': '#0000ff bold',    
            'arrow': '#ff0000',       
        })
        
        self.session = PromptSession(style=self.style)
        
        self.current_dir = os.getcwd()
        
        # self.storage_client = StorageClient()

    def get_prompt(self, extra_str = None):
        username = os.getenv('USER', 'user')
        path = os.path.basename(self.current_dir)
        if extra_str:
            return [
                ('class:prompt', f'🚀 {username}'),
                ('class:arrow', ' ⟹  '),
                ('class:path', f'{path}'),
                ('class:arrow', ' ≫ '),
                ('class:prompt', extra_str)
            ]
        else:
            return [
                ('class:prompt', f'🚀 {username}'),
                ('class:arrow', ' ⟹  '),
                ('class:path', f'{path}'),
                ('class:arrow', ' ≫ ')
            ]
        
    def display_help(self):
        """显示 AIOS 终端的可用命令及其描述的帮助信息。"""
        # 使用 rich.Table 创建一个表格对象，设置显示表头并为表头应用加粗洋红色样式
        help_table = Table(show_header=True, header_style="bold magenta")
        # 向表格添加第一列 "Command"，并应用青色样式
        help_table.add_column("Command", style="cyan")
        # 向表格添加第二列 "Description"，并应用绿色样式
        help_table.add_column("Description", style="green")
        
        # Add command descriptions
        # 向表格添加一行，内容为 "help" 命令及其描述
        help_table.add_row("help", "Show this help message")
        # 向表格添加一行，内容为 "exit" 命令及其描述
        help_table.add_row("exit", "Exit the terminal")
        # # help_table.add_row("list agents --offline", "List all available offline agents")
        # 向表格添加一行，内容为 "list agents --online" 命令及其描述
        help_table.add_row("list agents --online", "List all available agents on the agenthub")
        # 向表格添加一行，内容为 "<natural language>" 提示及其描述
        help_table.add_row("<natural language>", "Execute semantic file operations using natural language")
        
        # 使用 rich.Panel 将 help_table 包装在一个带有蓝色边框和标题 "Available Commands" 的面板中，并打印到控制台
        self.console.print(Panel(help_table, title="Available Commands", border_style="blue"))


    def handle_list_agents(self, args: str):
        """Handle the 'list agents' command with different parameters.
        
        Args:
            args: The arguments passed to the list agents command (--offline or --online)
        """
        if '--offline' in args:
            agents = get_offline_agents()
            self.console.print("\nAgents that have been installed:")
            for agent in agents:
                self.console.print(f"- {agent}")
        elif '--online' in args:
            agents = get_online_agents()
            self.console.print("\nAvailable agents on the agenthub:")
            for agent in agents:
                self.console.print(f"- {agent}")
        else:
            self.console.print("[red]Invalid parameter. Use --offline or --online[/red]")
            self.console.print("Example: list agents --offline")

    def run(self):
        # 创建一个欢迎消息的文本对象，并应用加粗青色样式
        welcome_msg = Text("Welcome to AIOS Terminal! Type 'help' for available commands.", style="bold cyan")
        # 使用 rich.Panel 打印带有绿色边框的欢迎面板
        self.console.print(Panel(welcome_msg, border_style="green"))
        
        # 设置默认的挂载根目录路径为当前工作目录下的 'root' 文件夹
        root_dir = self.current_dir + "/root"
        
        # --- 文件系统挂载选择循环 ---
        while True:
            # 提示用户是否要自定义挂载路径，使用 get_prompt 显示自定义提示文本
            mount_choice = self.session.prompt(self.get_prompt(extra_str=f"Do you want to mount AIOS Semantic File System to a specific directory you want? By default, it will be mounted at {root_dir}. [y/n] "))
            if mount_choice == 'y':
                # 如果用户选择 'y'，则提示用户输入绝对路径
                root_dir = self.session.prompt(self.get_prompt(extra_str=f"Enter the absolute path of the directory to mount: "))
                # 用户输入路径后，退出挂载选择循环
                break
            elif mount_choice == 'n':
                # 如果用户选择 'n'，则使用默认路径，退出挂载选择循环
                # # self.console.print("[red]Storage not mounted. Some features may be unavailable.[/red]")
                break
            else:
                # 如果用户输入了非 'y' 或 'n' 的内容，则提示输入无效，并继续循环
                self.console.print("[red]Invalid input. Please enter 'y' or 'n'.[/red]")
                
        # # breakpoint() # 可用于调试，暂停执行
        
        # 调用 cerebrum.storage.apis 中的 mount 函数，将 AIOS 语义文件系统挂载到选定的 root_dir
        # 指定 agent_name 为 "terminal"，标识此挂载操作来自终端
        mount(agent_name="terminal", root_dir=root_dir)
        
        # 创建挂载成功消息的文本对象，并应用加粗青色样式
        mounted_message = Text(f"The semantic file system is mounted at {root_dir}", style="bold cyan")
        # 打印挂载成功的消息
        self.console.print(mounted_message)
                
        # --- 主交互循环 ---
        while True:
            try:
                # 显示标准的命令提示符，并获取用户输入的命令
                command = self.session.prompt(self.get_prompt())
                
                # 检查用户是否输入 'exit' 以退出终端
                if command == 'exit':
                    # 打印再见消息（黄色），然后退出主交互循环
                    self.console.print("[yellow]Goodbye! 👋[/yellow]")
                    break # 退出 while True 循环
                    
                # 检查用户是否输入 'help' 以显示帮助信息
                if command == 'help':
                    # 调用 display_help 方法显示帮助，然后跳过本次循环，等待下一次输入
                    self.display_help()
                    continue # 跳过后续处理
                
                # 检查用户是否输入以 'list agents' 开头的命令
                if command.startswith('list agents'):
                    # 提取命令参数部分（去掉 'list agents'）
                    args = command[len('list agents'):].strip()
                    # 调用 handle_list_agents 方法处理代理列表请求，然后跳过本次循环
                    self.handle_list_agents(args)
                    continue # 跳过后续处理
                
                # --- 核心：处理自然语言命令 ---
                # 如果输入不是内置命令，则将其视为自然语言语义文件操作指令
                # 调用 cerebrum.llm.apis 中的 llm_operate_file 函数
                command_response = llm_operate_file(
                    agent_name="terminal", # 标识请求来源为终端
                    messages=[{"role": "user", "content": command}], # 将用户输入封装为 LLM 消息
                    tools=[], # 传递空工具列表（可能 LLM 内部有默认工具集）
                    base_url=config.get('kernel', 'base_url') # 从配置中获取 AIOS 内核地址
                )
                # 将 LLM 返回的操作结果封装为带加粗绿色样式的文本对象
                command_output = Text(command_response, style="bold green")
                # 打印 LLM 的操作结果到终端
                self.console.print(command_output)
                
                # # 以下为被注释掉的旧代码或伪代码
                # # response = self._post_semantic_command(command)
                
                # # if cmd in self.commands:
                # #     self.commands[cmd](*args)
                # # else:
                # #     self.console.print(f"[red]Unknown command: {cmd}[/red]")
                    
            except KeyboardInterrupt:
                # 捕获 Ctrl+C 信号，不退出程序，仅继续下一次循环（等待新输入）
                continue
            except EOFError:
                # 捕获 Ctrl+D (EOF) 信号，退出主交互循环
                break
            except Exception as e:
                # 捕获所有其他未预期的异常，打印错误信息（红色），然后继续下一次循环
                self.console.print(f"[red]Error: {str(e)}[/red]")


if __name__ == "__main__":
    terminal = AIOSTerminal()
    terminal.run()