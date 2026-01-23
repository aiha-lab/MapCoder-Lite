from Datasets.Dataset import Dataset
from Datasets.MBPPDataset import MBPPDataset
from Datasets.APPSDataset import APPSDataset, APPSTrainDataset, APPSSmallDataset
from Datasets.XCodeDataset import XCodeDataset, XCodeEasyDataset, XCodeSmallDataset, XCodeTrainDataset
from Datasets.HumanEvalDataset import HumanDataset
from Datasets.CodeContestDataset import CodeContestDataset, CodeContestTrainDataset, CodeContestSmallDataset

class DatasetFactory:
    @staticmethod
    def get_dataset_class(dataset_name):
        if dataset_name == "APPS":
            return APPSDataset
        elif dataset_name == "APPSTrain":
            return APPSTrainDataset
        elif dataset_name == "APPSSmall":
            return APPSSmallDataset
        elif dataset_name == "MBPP":
            return MBPPDataset
        elif dataset_name == "xCodeEval":
            return XCodeDataset
        elif dataset_name == "xCodeEvalEasy":
            return XCodeEasyDataset
        elif dataset_name == "xCodeEvalSmall":
            return XCodeSmallDataset
        elif dataset_name == "xCodeTrain":
            return XCodeTrainDataset
        elif dataset_name == "HumanEval":
            return HumanDataset
        elif dataset_name == "Human":
            return HumanDataset
        elif dataset_name == "CC":
            return CodeContestDataset
        elif dataset_name == "CCSmall":
            return CodeContestSmallDataset
        elif dataset_name == "CCTrain":
            return CodeContestTrainDataset
        else:
            raise Exception(f"Unknown dataset name {dataset_name}")
