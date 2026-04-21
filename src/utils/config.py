class Config:
    def __init__(self, config_dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                value = Config(value)
            setattr(self, key, value)
            
    def __repr__(self):
        return f"Config({self.__dict__})"
    
    def items(self):
        return self.__dict__.items()
