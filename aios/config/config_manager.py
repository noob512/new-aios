import os
import yaml
from typing import Any, Optional

class ConfigManager:
    """
    AIOS 系统的配置管理器单例类。
    用于集中管理所有配置设置，如 API 密钥、LLM 配置、存储配置等。
    遵循单例模式，确保全局只有一个配置实例。

    类变量:
        _instance (ConfigManager): 类的单例实例
        config_path (str): 配置文件的路径
        config (dict): 包含所有配置设置的字典

    示例:
        # 获取全局配置实例
        config_manager = ConfigManager()
        
        # 更新 API 密钥
        config_manager.update_api_key("openai", "sk-...")
        
        # 获取 LLM 配置
        llm_config = config_manager.get_llms_config()
    """
    # 类变量，用于存储单例实例
    _instance = None
    
    def __new__(cls):
        """
        单例模式的实现，确保只创建一个 ConfigManager 实例。
        
        Returns:
            ConfigManager: 单例实例
        """
        # 如果实例尚未创建，则创建一个新的
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """
        初始化 ConfigManager 实例（仅在第一次创建时执行）。
        从默认的 config.yaml 文件加载配置。
        """
        # 防止重复初始化，确保 config 属性只在第一次创建时设置
        if not hasattr(self, 'config'):
            # 配置文件路径设置为 aios/config/config.yaml
            self.config_path = os.path.join(
                os.path.dirname(__file__),  # 获取当前文件 (config.py) 所在目录 (aios/config)
                'config.yaml'               # 配置文件名
            )
            # 加载配置文件内容
            self.load_config()
    
    def load_config(self):
        """
        从 YAML 文件加载配置。
        
        Raises:
            FileNotFoundError: 如果配置文件不存在
        """
        # 检查配置文件是否存在
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found at {self.config_path}")
            
        # 以只读模式打开配置文件
        with open(self.config_path, 'r') as f:
            # 使用 yaml.safe_load 安全地加载 YAML 内容到字典中
            self.config = yaml.safe_load(f)
    
    def save_config(self):
        """
        将当前内存中的配置保存回 YAML 文件。
        """
        # 以写入模式打开配置文件
        with open(self.config_path, 'w') as f:
            # 将内存中的 config 字典安全地转储到 YAML 文件
            yaml.safe_dump(self.config, f)
    
    def update_api_key(self, provider: str, api_key: str):
        """
        在配置中更新指定提供商的 API 密钥。
        
        Args:
            provider (str): API 提供商的名称 (例如 "openai", "anthropic")
            api_key (str): 要存储的 API 密钥
            
        示例:
            config_manager.update_api_key("openai", "sk-...")
        """
        # 确保 config 字典中存在 "api_keys" 键
        if "api_keys" not in self.config:
            self.config["api_keys"] = {}
        # 更新指定提供商的 API 密钥
        self.config["api_keys"][provider] = api_key
        # 立即保存到文件
        self.save_config()
    
    def update_llm_config(self, model: str, backend: str):
        """
        更新默认的 LLM 配置。
        
        Args:
            model (str): 模型标识符
            backend (str): 要使用的后端服务
            
        示例:
            config_manager.update_llm_config("gpt-4", "openai")
        """
        # 确保 config 字典中存在 "llm" 键
        if "llm" not in self.config:
            self.config["llm"] = {}
        # 更新默认模型和后端
        self.config["llm"]["default_model"] = model
        self.config["llm"]["backend"] = backend
        # 立即保存到文件
        self.save_config()
    
    def refresh(self):
        """
        从文件重新加载配置，以获取最新的更改。
        """
        self.load_config()
    
    def get_api_key(self, provider: str) -> Optional[str]:
        """
        检索指定提供商的 API 密钥，同时检查配置文件和环境变量。
        
        Args:
            provider (str): API 提供商的名称 (例如 "openai", "anthropic")
            
        Returns:
            Optional[str]: 如果找到则返回 API 密钥，否则返回 None
            
        示例:
            api_key = config_manager.get_api_key("openai")
            if api_key:
                # 使用 API 密钥
                pass
        """
        # 打印调试信息，显示正在获取哪个提供商的 API 密钥
        print(f"\n=== ConfigManager: Getting API key for {provider} ===")
        
        # 首先尝试从配置文件中获取 API 密钥
        api_key = None
        if provider == "huggingface":
            # Hugging Face 的配置结构可能不同，特殊处理
            api_key = self.config.get("api_keys", {}).get("huggingface", {})
        else:
            # 从配置文件的 api_keys 部分获取
            api_key = self.config.get("api_keys", {}).get(provider)
        
        print(f"- Checking config.yaml: {'Found' if api_key else 'Not found'}")
        
        # 如果在配置文件中没有找到，则尝试从环境变量获取
        if not api_key:
            # 定义提供商名称到环境变量名称的映射
            env_var_map = {
                "openai": "OPENAI_API_KEY",
                "gemini": "GEMINI_API_KEY", 
                "groq": "GROQ_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "huggingface": "HF_AUTH_TOKEN"
            }
            # 如果该提供商在映射中，则尝试获取环境变量
            if provider in env_var_map:
                env_var = env_var_map[provider]
                # 从操作系统环境变量中获取值
                api_key = os.environ.get(env_var)
                print(f"- Checking environment variable {env_var}: {'Found' if api_key else 'Not found'}")
            
        return api_key
    
    def get_llms_config(self) -> dict:
        """
        获取 LLM 配置设置。
        
        Returns:
            dict: 包含 LLM 配置的字典
            
        示例:
            llm_config = config_manager.get_llms_config()
            default_model = llm_config.get("default_model")
        """
        # 从配置字典中获取 'llms' 部分的内容
        return self.config.get('llms', {})
    
    def get_router_config(self) -> dict:
        """
        获取路由配置设置。
        
        Returns:
            dict: 包含路由配置的字典
        """
        # 从配置字典的 'llms' 部分再获取 'router' 子部分
        return self.config.get("llms", {}).get("router", {})
    
    def get_storage_config(self) -> dict:
        """
        获取存储配置设置。
        
        Returns:
            dict: 包含存储配置的字典
            
        示例:
            storage_config = config_manager.get_storage_config()
            storage_path = storage_config.get("path")
        """
        # 从配置字典中获取 'storage' 部分的内容
        return self.config.get("storage", {})
    
    def get_memory_config(self) -> dict:
        """
        获取内存配置设置。
        
        Returns:
            dict: 包含内存配置的字典
            
        示例:
            memory_config = config_manager.get_memory_config()
            memory_type = memory_config.get("type")
        """
        # 从配置字典中获取 'memory' 部分的内容
        return self.config.get("memory", {})

    def get_tool_config(self) -> dict:
        """
        获取工具配置设置。
        
        Returns:
            dict: 包含工具配置的字典
            
        示例:
            tool_config = config_manager.get_tool_config()
            enabled_tools = tool_config.get("enabled")
        """
        # 从配置字典中获取 'tool' 部分的内容
        return self.config.get("tool", {})
    
    def get_mcp_server_script_path(self) -> str:
        """
        获取 MCP 服务器脚本的路径。
        该路径基于当前工作目录和配置文件中的相对路径。
        """
        # 获取配置中 'tool' 部分下的 'mcp_server_script_path'，然后与当前工作目录拼接
        return os.path.join(os.getcwd(), self.config.get("tool", {}).get("mcp_server_script_path"))
    
    def get_scheduler_config(self) -> dict:
        """
        获取调度器配置设置。
        
        Returns:
            dict: 包含调度器配置的字典
            
        示例:
            scheduler_config = config_manager.get_scheduler_config()
            max_tasks = scheduler_config.get("max_concurrent_tasks")
        """
        # 从配置字典中获取 'scheduler' 部分的内容
        return self.config.get("scheduler", {})
    
    def get_agent_factory_config(self) -> dict:
        """
        获取 Agent 工厂配置设置。
        
        Returns:
            dict: 包含 Agent 工厂配置的字典
            
        示例:
            factory_config = config_manager.get_agent_factory_config()
            agent_types = factory_config.get("available_agents")
        """
        # 从配置字典中获取 'agent_factory' 部分的内容
        return self.config.get("agent_factory", {})
    
    def get_server_config(self) -> dict:
        """
        获取服务器配置设置。
        
        Returns:
            dict: 包含服务器配置的字典
            
        示例:
            server_config = config_manager.get_server_config()
            host = server_config.get("host")
            port = server_config.get("port")
        """
        # 从配置字典中获取 'server' 部分的内容
        return self.config.get("server", {})
    
    # def get_kernel_config(self) -> dict:
    #     """Get kernel configuration"""
    #     return self.config.get("kernel", {})

# 创建一个全局配置实例，供其他模块导入使用
config = ConfigManager() 