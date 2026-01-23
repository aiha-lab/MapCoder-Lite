from promptings.CoT import CoTStrategy
from promptings.Direct import DirectStrategy
from promptings.Analogical import AnalogicalStrategy
from promptings.SelfPlanning import SelfPlanningStrategy

from promptings.MapCoder import MapCoder as MapCoder
from promptings.MapCoderRPC import MapCoderRPC as MapCoderRPC
from promptings.MapCoderD import MapCoderD as MapCoderD
from promptings.RPC_Supervisor import RPC_Supervisor as RPC_Supervisor

class PromptingFactory:
    @staticmethod
    def get_prompting_class(prompting_name):
        if prompting_name == "CoT":
            return CoTStrategy
        elif prompting_name == "MapCoder":
            return MapCoder
        elif prompting_name == "MapCoderRPC":
            return MapCoderRPC
        elif prompting_name == "MapCoderD":
            return MapCoderD
        elif prompting_name == "Direct":
            return DirectStrategy
        elif prompting_name == "Analogical":
            return AnalogicalStrategy
        elif prompting_name == "SelfPlanning":
            return SelfPlanningStrategy
        elif prompting_name == "RPC_Supervisor":
            return RPC_Supervisor
        else:
            raise Exception(f"Unknown prompting name {prompting_name}")
