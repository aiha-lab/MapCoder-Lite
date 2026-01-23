from typing import List
import tiktoken
import os
import copy
import time
import torch
import sys
import signal

from models.Base import BaseModel
from Datasets.Dataset import Dataset
from Datasets.XCodeDataset import XCodeDataset, XCodeEasyDataset, XCodeTrainDataset, XCodeSmallDataset
from results.Results import Results
from utils.parse import parse_response
from models.ModelFactory import ModelFactory


class BaseStrategy(object):
    def __init__(
        self,
        retrieval: BaseModel,
        planning: BaseModel,
        confidence: BaseModel,
        coding: BaseModel,
        debugging: BaseModel,
        data: Dataset,
        language: str,
        pass_at_k: int,
        results: Results,
        verbose: bool = True,
        track: str = None,
        **kwargs
    ):
        self.retrieval = retrieval
        self.planning = planning
        self.confidence = confidence
        self.coding = coding
        self.debugging = debugging
        self.data = data
        self.pass_at_k = pass_at_k
        self.results = results
        self.language = language
        self.verbose = verbose
        self.track = track
        
    def gpt_chat(self, processed_input: List[dict]) -> (str, int, int):
        return self.coding.prompt(processed_input=processed_input)

    def gen_retrieval(self, processed_input: List[dict], with_lora=True) -> (str, int, int):
        return self.retrieval.prompt(processed_input=processed_input, with_lora=with_lora)

    def gen_planning(self, processed_input: List[dict], with_lora=True) -> (str, int, int):
        return self.planning.prompt(processed_input=processed_input, with_lora=with_lora)

    def gen_confidence(self, processed_input: List[dict], with_lora=True) -> (str, int, int):
        return self.confidence.prompt(processed_input=processed_input, with_lora=with_lora)

    def gen_coding(self, processed_input: List[dict], with_lora=True) -> (str, int, int):
        return self.coding.prompt(processed_input=processed_input, with_lora=with_lora)

    def gen_debugging(self, processed_input: List[dict], with_lora=True) -> (str, int, int):
        return self.debugging.prompt(processed_input=processed_input, with_lora=with_lora)

    def run_single_pass(self, item: dict):
        pass

    def run(self):

        start_time = time.time()

        num_items = len(self.data)
        num_success = 0

        # exist_id = []
        # for i, item in enumerate(self.results):
        #     result = self.results[i]
        #     exist_id.append(result["task_id"])

        retrieval_fail = 0
        confidence_fail = 0
        debugging_pass = 0

        for i, item in enumerate(self.data):
            print("", flush=True, end="")

            # if i < len(self.results):
            #     is_passing = self.results[i]["is_solved"]
            #     """
            #     if not is_passing:
            #         for response in self.results[i]["source_codes"]:
            #             cur_imp = response
            #             # parse_response(
            #             #     response,
            #             #     item["entry_point"]
            #             # )
            #             is_passing = self.data.evaluate(
            #                 item=item,
            #                 cur_imp=cur_imp,
            #                 language=self.language
            #             )
            #             if is_passing:
            #                 break
            #     """
            #     if is_passing:
            #         num_success += 1

            #     if self.verbose:
            #         print(f'completed {i+1}/{num_items}, Solved: {is_passing}, number of success = {num_success}/{i+1}, acc = {round(num_success/(i+1)*100, 2)}')

            #     continue
            # import pdb; pdb.set_trace()

            if i < len(self.results):
            # task_id = "HumanEval/" + str(i)
            # if task_id in exist_id:
                item = copy.deepcopy(self.results[i])
                cur_pass = len(item["source_codes"])
                is_solved = item["is_solved"]
                cur_imp = item["source_codes"][-1]
            else:
                item = copy.deepcopy(item)
                item["source_codes"] = []
                item["responses"] = []
                item["prompt_tokens"] = []
                item["completion_tokens"] = []
                item["no_of_try"] = 0
                item["gen_fail"] = 0

                cur_pass = 0
                is_solved = False
                cur_imp = ""

            while cur_pass < self.pass_at_k and not is_solved:
                # import pdb; pdb.set_trace()
                # response, prompt_tokens, completion_tokens = self.run_single_pass(
                #         item)

                try:
                    response, prompt_tokens, completion_tokens = self.run_single_pass(
                        item)
                except Exception as e:
                    print("Error: ", e)
                    time.sleep(5)
                    response, prompt_tokens, completion_tokens = "", [], []
                    item["gen_fail"] += 1
                
                # print(f"response: {response}")

                # for fail_cnt in range(5):
                #     try:
                #         response, prompt_tokens, completion_tokens = self.run_single_pass(
                #             item)
                #         # torch.cuda.empty_cache()
                #         break
                #     except Exception as e:
                #         time.sleep(5)
                #         pass
                # if fail_cnt == 4:
                #     sys.exit(1)

                class TimeoutException(Exception):
                    pass

                def handler(signum, frame):
                    raise TimeoutException()

                signal.signal(signal.SIGALRM, handler)
                signal.alarm(120)
                try:
                    if hasattr(self, "parse_code"):
                        cur_imp = self.parse_code(response)
                    else:
                        cur_imp = parse_response(response)
                except TimeoutException:
                    print("TimeoutException: ", response)
                    cur_imp = ""
                    item["gen_fail"] += 1
                finally:
                    signal.alarm(0)
                    # cur_imp = parse_response(response, item.get("entry_point", None))

                item["source_codes"].append(cur_imp)
                item["responses"].append(response)
                item["prompt_tokens"].append(prompt_tokens)
                item["completion_tokens"].append(completion_tokens)
                item["no_of_try"] += 1
                # if not self.track:
                XCODE_CLASSES = (XCodeDataset, XCodeEasyDataset, XCodeTrainDataset, XCodeSmallDataset)
                if self.track and isinstance(self.data, XCODE_CLASSES):
                    print("Don't need to evaluate for track")              
                else:
                    is_solved = self.data.evaluate(
                        item=item,
                        cur_imp=cur_imp,
                        language=self.language
                    )

                cur_pass += 1

            if is_solved:
                num_success += 1

            item["is_solved"] = is_solved
            item["language"] = self.language
            item["task_id"] = item[self.data.id_key]

            # Extracting the key features from the item
            if "api_calls" in item:
                # if item["api_calls"] == 1:
                #     retrieval_fail += 1
                # if item["api_calls"] > 1 and item["api_calls"] < 8 and not is_solved:
                #     planning_fail += 1
                if item["api_calls"] > 8 and item["api_calls"] != 14 and item["api_calls"] != 20 and is_solved:
                    debugging_pass += 1
                retrieval_fail += item["ret_fail"]
                confidence_fail += item["conf_fail"]

            if i < len(self.results):
                self.results.results[i] = item
                self.results.save_results()
            else:
                self.results.add_result(item)

            if self.verbose:
                print(
                    f'completed {i+1}/{num_items}, Solved: {self.results[i]["is_solved"]}, number of success = {num_success}/{i+1}, acc = {round(num_success/(i+1)*100, 2)}')
                print(f'Retrieval parsing fail: {retrieval_fail}/{num_items}')
                print(f'Planning parsing fail: {confidence_fail}/{num_items}')

            # break
        
        end_time = time.time()
        duration = end_time - start_time
        print(f"Time taken: {duration} seconds")

        print(f"Retrieval parsing fail: {retrieval_fail}/{num_items}")
        print(f"Confidence parsing fail: {confidence_fail}/{num_items}")
        print(f"Debugging pass: {debugging_pass}/{num_items}")

        filename = f"./outputs/record/record.txt"
        directory = os.path.dirname(filename)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        with open(filename, "a") as file:
            result_path = self.results.result_path
            file.write(f"Result path: {result_path}\n")
            # if agent has lora_path, write it to the record
            agents = [self.retrieval, self.planning, self.confidence, self.coding, self.debugging]
            for agent in agents:
                if hasattr(agent, "lora_path"):
                    file.write(f"LoRA path for {agent.__class__.__name__}: {agent.lora_path}\n")
                if hasattr(agent, "model_path"):
                    file.write(f"Model path for {agent.__class__.__name__}: {agent.model_path}\n")
            file.write(f"Retrieval fail: {retrieval_fail}/{num_items}\n")
            file.write(f"Planning fail: {confidence_fail}/{num_items}\n")
            file.write(f"Debugging pass: {debugging_pass}/{num_items}\n")
            file.write(f"Success: {num_success}/{num_items}\n")
            file.write(f"Accuracy: {round(num_success/num_items*100, 2)}%\n")
            # hour, minute, second
            hours, remainder = divmod(duration, 3600)
            minutes, seconds = divmod(remainder, 60)
            file.write(f"Time taken: {int(hours)}:{int(minutes)}:{int(seconds)}\n")
            file.write(f"-----------------------------------\n")