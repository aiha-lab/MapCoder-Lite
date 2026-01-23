from typing import List
import tiktoken
import os
import json
import re
import sys
import time
import signal

from copy import deepcopy
import xml.etree.ElementTree as ET

from .Base import BaseStrategy
from models.Base import BaseModel

from Datasets.Dataset import Dataset
from Datasets.APPSDataset import APPSDataset
from Datasets.MBPPDataset import MBPPDataset
from Datasets.XCodeDataset import XCodeDataset, XCodeTrainDataset
from Datasets.HumanEvalDataset import HumanDataset
from Datasets.CodeContestDataset import CodeContestDataset, CodeContestTrainDataset

from results.Results import Results
from evaluations.func_evaluate import evaluate_io

mapping = {
    1: "one (01)",
    2: "two (02)",
    3: "three (03)",
    4: "four (04)",
    5: "five (05)",
    6: "six (06)",
    7: "seven (07)",
    8: "eight (08)",
    9: "nine (09)",
}

# KB + Exemplars + Example Planning + Problem Planning + Code Generation + Sample IO testing + Code Improvement


class MapCoder(BaseStrategy):
    def __init__(
        self,
        k: int = 3,
        t: int = 5,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.k = k
        self.t = t
        print(f"t for debugging: {t}")

    def xml_to_dict(self, element):
        result = {}
        for child in element:
            if child:
                child_data = self.xml_to_dict(child)
                if child.tag in result:
                    if isinstance(result[child.tag], list):
                        result[child.tag].append(child_data)
                    else:
                        result[child.tag] = [result[child.tag], child_data]
                else:
                    result[child.tag] = child_data
            else:
                result[child.tag] = child.text
        return result

    def parse_xml(self, response: str) -> dict:
        if '```xml' in response:
            response = response.replace('```xml', '')
        if '```' in response:
            response = response.replace('```', '')

        try:
            root = ET.fromstring(response)
        except:
            try:
                start_root = response.find('<root>')
                end_root = response.rfind('</root>') + len('</root>')
                if start_root != -1 and end_root != -1:
                    # <root> and </root> tags are present
                    cleaned_response = response[start_root:end_root]
                    root = ET.fromstring(cleaned_response)
                else:
                    root = ET.fromstring('<root>\n' + response + '\n</root>')
            except:
                root = ET.fromstring('<root>\n' + response)
        return self.xml_to_dict(root)

    def parse_code(self, response: str) -> str:
        if "```" not in response:
            return response

        code_pattern = r'```((.|\n)*?)```'
        if "```Python" in response:
            code_pattern = r'```Python((.|\n)*?)```'
        if "```Python3" in response:
            code_pattern = r'```Python3((.|\n)*?)```'
        if "```python" in response:
            code_pattern = r'```python((.|\n)*?)```'
        if "```python3" in response:
            code_pattern = r'```python3((.|\n)*?)```'
        if "```C" in response:
            code_pattern = r'```C((.|\n)*?)```'
        if "```c" in response:
            code_pattern = r'```c((.|\n)*?)```'
        if "```C++" in response:
            code_pattern = r'```C\+\+((.|\n)*?)```'
        if "```c++" in response:
            code_pattern = r'```c\+\+((.|\n)*?)```'
        if "```Java" in response:
            code_pattern = r'```Java((.|\n)*?)```'
        if "```java" in response:
            code_pattern = r'```java((.|\n)*?)```'
        if "```Node" in response:
            code_pattern = r'```Node((.|\n)*?)```'
        if "```node" in response:
            code_pattern = r'```node((.|\n)*?)```'
        if "```Rust" in response:
            code_pattern = r'```Rust((.|\n)*?)```'
        if "```rust" in response:
            code_pattern = r'```rust((.|\n)*?)```'
        if "```PHP" in response:
            code_pattern = r'```PHP((.|\n)*?)```'
        if "```php" in response:
            code_pattern = r'```php((.|\n)*?)```'
        if "```Go" in response:
            code_pattern = r'```Go((.|\n)*?)```'
        if "```go" in response:
            code_pattern = r'```go((.|\n)*?)```'
        if "```Ruby" in response:
            code_pattern = r'```Ruby((.|\n)*?)```'
        if "```ruby" in response:
            code_pattern = r'```ruby((.|\n)*?)```'
        if "```C#" in response:
            code_pattern = r'```C#((.|\n)*?)```'
        if "```c#" in response:
            code_pattern = r'```c#((.|\n)*?)```'
        if "```csharp" in response:
            code_pattern = r'```csharp((.|\n)*?)```'

        code_blocks = re.findall(code_pattern, response, re.DOTALL)

        if type(code_blocks[-1]) == tuple or type(code_blocks[-1]) == list:
            code_str = "\n".join(code_blocks[-1])
        elif type(code_blocks[-1]) == str:
            code_str = code_blocks[-1]
        else:
            code_str = response

        return code_str

    @staticmethod
    def trim_text(text: str, trimmed_text: str):
        return text.replace(trimmed_text, '').strip()

    @staticmethod
    def replace_tag(text: str, tag: str):
        if f'<{tag}><![CDATA[' in text and f']]></{tag}>' in text:
            return text 
        else:
            return text.replace(f'<{tag}>', f'<{tag}><![CDATA[').replace(f'</{tag}>', f']]></{tag}>').strip()

    @staticmethod
    def get_sample_io_str(sample_io: any) -> str:
        if len(sample_io) > 0:
            if type(sample_io[0]) == str:
                return "\n".join(sample_io)
            if type(sample_io[0]) == dict:
                return "\n".join([f"Input:\n{io['input']}\nExpected output:\n{io['output'][0]}" for io in sample_io])
        return sample_io

    def run_single_pass(self, item: dict):

        if self.track:
            self.t = 3
        
        print("", flush=True)

        item['ret_time'] = item.get('ret_time', 0)
        item['plan_time'] = item.get('plan_time', 0)
        item['code_time'] = item.get('code_time', 0)
        item['debug_time'] = item.get('debug_time', 0)

        item['ret_pr_tokens'] = item.get('ret_pr_tokens', 0)
        item['ret_comp_tokens'] = item.get('ret_comp_tokens', 0)
        item['plan_pr_tokens'] = item.get('plan_prompt_tokens', 0)
        item['plan_comp_tokens'] = item.get('plan_comp_tokens', 0)
        item['code_pr_tokens'] = item.get('code_prompt_tokens', 0)
        item['code_comp_tokens'] = item.get('code_comp_tokens', 0)
        item['debug_pr_tokens'] = item.get('debug_prompt_tokens', 0)
        item['debug_comp_tokens'] = item.get('debug_comp_tokens', 0)
        
        item['ret_api_calls'] = item.get('ret_api_calls', 0)
        item['plan_api_calls'] = item.get('plan_api_calls', 0)
        item['code_api_calls'] = item.get('code_api_calls', 0)
        item['debug_api_calls'] = item.get('debug_api_calls', 0)

        # Failures
        item['ret_fail'] = item.get('ret_fail', 0)
        item['conf_fail'] = item.get('conf_fail', 0)

        tracked = []

#         input_kb_exemplars = [
#             {
#                 "role": "user",
#                 "content": f"""Given a problem, provide relevant problems then identify the algorithm behind it and also explain the tutorial of the algorithm.
# # Problem:
# {self.data.get_prompt(item)}

# # Exemplars:
# Recall {mapping[self.k]} relevant and distinct problems (different from problem mentioned above). For each problem,
# 1. describe it
# 2. generate {self.language} code step by step to solve that problem
# 3. finally generate a planning to solve that problem

# # Algorithm:

# ----------------
# Important:
# Your response must follow the following xml format - (there should be nothing outside the root tag)

# <root>
# <problem>
# # Recall {mapping[self.k]} relevant and distinct problems (different from problem mentioned above). Write each problem in the following format.
# <description>
# # Describe the problem.
# </description>
# <code>
# # Let's think step by step to solve this problem in {self.language} programming language.
# </code>
# <planning>
# # Planning to solve this problem. Make sure the tag is closed properly.
# </planning>
# </problem>

# # similarly add more problems here...

# <algorithm>
# # Identify the algorithm (Brute-force, Dynamic Programming, Divide-and-conquer, Greedy, Backtracking, Recursive, Binary search, and so on) that needs to be used to solve the original problem.
# # Write a useful tutorial about the above mentioned algorithms. Provide a high level generic tutorial for solving this types of problem. Do not generate code.
# # Do not add other tags inside the algorithm tag.
# </algorithm>
# </root>
# """,
#             },
#         ]


        input_kb_exemplars = [
            {
                "role": "user",
                "content": f"""Given a problem, provide relevant problems then identify the algorithm behind it and also explain the tutorial of the algorithm.
# Problem:
{self.data.get_prompt(item)}

# Exemplars:
Recall {mapping[self.k]} relevant and distinct problems (different from problem mentioned above). For each problem,
1. describe it
2. generate {self.language} code step by step to solve that problem
3. finally generate a planning to solve that problem

# Algorithm:

----------------
Important:
Your response must follow the following xml format-

<root>
<problem>
# Recall {mapping[self.k]} relevant and distinct problems (different from problem mentioned above). Write each problem in the following format.
<description>
# Describe the problem.
</description>
<code>
# Let's think step by step to solve this problem in {self.language} programming language.
</code>
<planning>
# Planning to solve this problem.
</planning>
</problem>

# similarly add more problems here...

<algorithm>
# Identify the algorithm (Brute-force, Dynamic Programming, Divide-and-conquer, Greedy, Backtracking, Recursive, Binary search, and so on) that needs to be used to solve the original problem.
# Write a useful tutorial about the above mentioned algorithms. Provide a high level generic tutorial for solving this types of problem. Do not generate code.
</algorithm>
</root>
""",
            },
        ]

        print("\n###############################################################")
        print("######################## Retrieval Agent ######################")
        print("###############################################################")
        print("\n\n_______________________________________________________")
        print("Input for knowledge base and exemplars: ")
        print(input_kb_exemplars[0]['content'], flush=True)

        # response, pr_tok, com_tok = self.gpt_chat(
        #     processed_input=input_kb_exemplars
        # )
        retrieval_time_start = time.time()
        response, pr_tok, com_tok = self.gen_retrieval(
            processed_input=input_kb_exemplars
        )

        retrieval_time_end = time.time()

        if self.track:
            # Create the JSON structure
            data = {
                "input": input_kb_exemplars,
                "output": response,
                "agent": "retrieval",
                "passed": False
            }
            tracked.append(data)

        item['ret_time'] = round(retrieval_time_end - retrieval_time_start, 2)
        item['ret_pr_tokens'] += pr_tok
        item['ret_comp_tokens'] += com_tok
        item['api_calls'] = item.get('api_calls', 0) + 1
        item['ret_api_calls'] += 1

        try:
            # Post processing
            response = self.trim_text(
                response, "# Identify the algorithm (Brute-force, Dynamic Programming, Divide-and-conquer, Greedy, Backtracking, Recursive, Binary search, and so on) that needs to be used to solve the original problem.")
            response = self.trim_text(
                response, "# Write a useful tutorial about the above mentioned algorithms. Provide a high level generic tutorial for solving this types of problem. Do not generate code.")
            response = self.trim_text(
                response, "# Planning to solve this problem:")
            response = self.trim_text(
                response, f"# Let's think step by step to solve this problem in {self.language} programming language.")
            response = self.replace_tag(response, 'algorithm')
            response = self.replace_tag(response, 'description')
            response = self.replace_tag(response, 'code')
            response = self.replace_tag(response, 'planning')

            print("\n\n_______________________________________________________")
            print("Response from knowledge base and exemplars: ")
            print(response, flush=True)
            
            response = self.parse_xml(response)
            
            if 'algorithm' in response:
                algorithm_prompt = f"## Relevant Algorithm to solve the next problem:\n{response['algorithm']}"
            elif 'root' in response and 'algorithm' in response['root']:
                algorithm_prompt = f"## Relevant Algorithm to solve the next problem:\n{response['root']['algorithm']}"
            else:
                raise Exception("Algorithm not found in response")

        except Exception as e:
            print("###############################################")
            print("########## Retrieval parsing failed  ##########")
            print("###############################################")
            print("\n\n_______________________________________________________")
            print("Response from knowledge base and exemplars: ")
            print(response, flush=True)
            print(f"Error: {e}")

            item['ret_fail'] += 1

            return "", 0, 0

        
        if type(self.data) == XCodeDataset or type(self.data) == XCodeTrainDataset:
            # There's no sample_io in XCodeDataset so we need to create it
            # Reconstruct the item[sample_io] using item['sample_input'] and item['sample_output']
            num_samples = len(item['sample_inputs'])
            item['sample_io'] = []
            for i in range(num_samples):
                item['sample_io'].append({
                    "input": item['sample_inputs'][i],
                    "output": [item['sample_outputs'][i]]
                })
        sample_io_prompt = f"## Sample Test cases: \n{self.get_sample_io_str(item['sample_io'])}\n"
        # if type(self.data) != MBPPDataset and type(self.data) != XCodeDataset else ""

        plannings = []

        for example_no, example in enumerate(response["problem"], start=1):
            example_problem = example["description"]
            example_planning = example["planning"]

            input_for_problem_planning = [
                {
                    "role": "user",
                    "content": f"Given a competitive programming problem generate a concrete planning to solve the problem.\n# Problem:\n{example_problem}\n# Planning:\n{example_planning}\n{algorithm_prompt}\n## Problem to be solved:\n{self.data.get_prompt(item)}\n{sample_io_prompt}\n## Planning:\n\n----------------\nImportant: You should give only the planning to solve the problem. Do not add extra explanation or words."
                }
            ]
            print("\n###############################################################")
            print("########################## Planning Agent ######################")
            print("################################################################")
            print("\n\n________________________")
            print(
                f"Input for our problem planning using example: {example_no}: ")
            print(input_for_problem_planning[0]['content'], flush=True)

            # planning, pr_tok_1, com_tok_1 = self.gpt_chat(
            #     input_for_problem_planning
            # )
            plan_time_start = time.time()
            planning, pr_tok_1, com_tok_1 = self.gen_planning(
                input_for_problem_planning
            )
            plan_time_end = time.time()

            if self.track:
                # Create the JSON structure
                data = {
                    "input": input_for_problem_planning,
                    "output": planning,
                    "agent": "plan",
                    "passed": False
                }
                tracked.append(data)

            item['plan_time'] += round(plan_time_end - plan_time_start, 2)
            item['plan_pr_tokens'] += pr_tok_1
            item['plan_comp_tokens'] += com_tok_1
            item['api_calls'] += 1
            item['plan_api_calls'] += 1

            # time.sleep(1)
            pr_tok += pr_tok_1
            com_tok += com_tok_1

            # planning = self.parse_xml(planning)
            # planning['confidence'] = int(str(planning['confidence']).strip())

            print("\n\n________________________")
            print("Response from our problem planning: ")
            print(planning, flush=True)

            input_for_planning_verification = [
                {
                    "role": "user",
                    "content": f"Given a competitive programming problem and a plan to solve the problem in {self.language}, tell whether the plan is correct to solve this problem.\n\n# Problem:\n{self.data.get_prompt(item)}\n# Planning:\n{planning}\n\n----------------\nImportant: Your response must follow the following xml format-```\n<root>\n<explanation> Discuss whether the given competitive programming problem is solvable by using the above mentioned planning.</explanation>\n<confidence> Confidence score regarding the solvability of the problem. Must be an integer between 0 and 100. </confidence>\n</root>\n```"
                }
            ]

            print("Input for planning verification: ")
            print(input_for_planning_verification[0]['content'], flush=True)

            # verification_res, pr_tok_1, com_tok_1 = self.gpt_chat(
            #     input_for_planning_verification
            # )
            plan_time_start = time.time()
            verification_res, pr_tok_1, com_tok_1 = self.gen_confidence(
                input_for_planning_verification
            )
            plan_time_end = time.time()

            if self.track:
                # Create the JSON structure
                data = {
                    "input": input_for_planning_verification,
                    "output": verification_res,
                    "agent": "conf",
                    "passed": False
                }
                tracked.append(data)

            item['plan_time'] += round(plan_time_end - plan_time_start, 2)
            item['plan_pr_tokens'] += pr_tok_1
            item['plan_comp_tokens'] += com_tok_1
            item['api_calls'] += 1
            item['plan_api_calls'] += 1
            # time.sleep(1)
            pr_tok += pr_tok_1
            com_tok += com_tok_1

            try:
                verification_res = self.replace_tag(
                    verification_res, 'explanation')
                verification_res = self.replace_tag(verification_res, 'confidence')

                verification_res = self.parse_xml(verification_res)

                if 'confidence' in verification_res:
                    verification_res['confidence'] = int(str(verification_res['confidence']).strip())
                elif 'root' in verification_res and 'confidence' in verification_res['root']:
                    verification_res['confidence'] = int(str(verification_res['root']['confidence']).strip())
                    del verification_res['root']['confidence']
                elif 'root' in verification_res and 'confidence' in verification_res['root'][0]:
                    verification_res['confidence'] = int(str(verification_res['root'][0]['confidence']).strip())
                    del verification_res['root'][0]['confidence']

                print("Response from planning verification: ")
                print(verification_res, flush=True)

            except Exception as e:
                print("###############################################")
                print("####### Confidence score Parsing failed #######")
                print("###############################################")
                print("Response from planning verification: ")
                print(verification_res, flush=True)
                print(f"Error: {e}")

                item['conf_fail'] += 1

                return "", 0, 0

            plannings.append((
                planning,
                verification_res['confidence'],
                example
            ))

            # if type(self.data) == MBPPDataset and verification_res['confidence'] == 100:
            #     break

        plannings.sort(key=lambda x: x[1], reverse=True)
        # time.sleep(1)

        if type(self.data) == APPSDataset or type(self.data) == CodeContestDataset or type(self.data) == CodeContestTrainDataset or type(self.data) == XCodeDataset or type(self.data) == XCodeTrainDataset:
            std_input_prompt = "## Note: Strictly follow the input and output format. The input should be taken from Standard input and output should be given to standard output. If you are writing a function then after the function definition take input using `input()` function then call the function with specified parameters and finally print the output of the function. Do not add extra print statement otherwise it will failed the test cases."
        else:
            std_input_prompt = ""

        for planning_with_ex in plannings:
            planning, confidence, example = planning_with_ex

            input_for_final_code_generation = [
                {
                    "role": "user",
                    "content": f"Given a competitive programming problem generate {self.language} code to solve the problem.\n{algorithm_prompt}\n## Problem to be solved:\n{self.data.get_prompt(item)}\n## Planning:\n{planning}\n{sample_io_prompt}\n## Let's think step by step.\n\n----------------\nImportant:\n{std_input_prompt}\n## Your response must contain only the {self.language} code to solve this problem. Do not add extra explanation or words."
                }
            ]
            print("\n###############################################################")
            print("######################## Coding Agent ##########################")
            print("################################################################")
            print("\n\n________________________")
            print("Input for final code generation: ")
            print(input_for_final_code_generation[0]['content'], flush=True)

            code_time_start = time.time()
            code, pr_tok_1, com_tok_1 = self.gen_coding(
                input_for_final_code_generation
            )
            code_time_end = time.time()

            if self.track:
                # Create the JSON structure
                data = {
                    "input": input_for_final_code_generation,
                    "output": code,
                    "agent": "code",
                    "passed": False
                }
                tracked.append(data)
            
            item['code_time'] += round(code_time_end - code_time_start, 2)
            item['code_pr_tokens'] += pr_tok_1
            item['code_comp_tokens'] += com_tok_1
            item['api_calls'] += 1
            item['code_api_calls'] += 1
            # time.sleep(1)

            class TimeoutException(Exception):
                pass

            def handler(signum, frame):
                raise TimeoutException()

            signal.signal(signal.SIGALRM, handler)
            signal.alarm(120)  # 120초 후 timeout

            try:
                code = self.parse_code(code)
            except TimeoutException:
                print("parse_code timeout!")
                code = ""  # 혹은 적절한 fallback
            finally:
                signal.alarm(0)  # 알람 해제
            pr_tok += pr_tok_1
            com_tok += com_tok_1
            
            print("\n\n________________________")
            print("Response from final code generation: ")
            print(code, flush=True)
            
            passed, test_log = self.data.evaluate_sample_io(
                item,
                code,
                self.language
            )

            if passed:
                print("________________________\n\n", flush=True)
                return code, pr_tok, com_tok

            response = f"## Planning: {planning}\n## Code:\n```\n{code}\n```"
            passed = False

            for i in range(1, self.t + 1):
                
                print("\n################################################################")
                print("######################## Debugging Agent ######################")
                print("###############################################################")

                print(f"Input for improving code generation: {i}")
                input_for_improving_code = [
                    {
                        "role": "user",
                        "content": f"Given a competitive programming problem you have generated {self.language} code to solve the problem. But the generated code can not pass sample test cases. Improve your code to solve the problem correctly.\n{algorithm_prompt}\n## Problem to be solved:\n{self.data.get_prompt(item)}\n{response}\n## Test Report:\n{test_log}\n## Modified Planning:\n## Let's think step by step to modify {self.language} Code for solving this problem.\n\n----------------\nImportant:\n{std_input_prompt}\n## Your response must contain the modified planning and then the {self.language} code inside ``` block to solve this problem."
                    }
                ]

                print("\n\n________________________")
                print("Input for improving code generation: ")
                print(input_for_improving_code[0]['content'], flush=True)

                # response, pr_tok_1, com_tok_1 = self.gpt_chat(
                #     input_for_improving_code
                # )
                debug_time_start = time.time()
                response, pr_tok_1, com_tok_1 = self.gen_debugging(
                    input_for_improving_code
                )
                debug_time_end = time.time()

                if self.track:
                    # Create the JSON structure
                    data = {
                        "input": input_for_improving_code,
                        "output": response,
                        "agent": "debug",
                        "passed": False
                    }
                    tracked.append(data)

                item['debug_time'] += round(debug_time_end - debug_time_start, 2)
                item['debug_pr_tokens'] += pr_tok_1
                item['debug_comp_tokens'] += com_tok_1
                item['api_calls'] += 1
                item['debug_api_calls'] += 1
                # time.sleep(1)

                signal.signal(signal.SIGALRM, handler)
                signal.alarm(120)  # 120초 후 timeout

                try:
                    code = self.parse_code(response)
                except TimeoutException:
                    print("parse_code timeout!")
                    break
                finally:
                    signal.alarm(0)  # 알람 해제
                pr_tok += pr_tok_1
                com_tok += com_tok_1

                print("\n\n________________________")
                print("Response from improving code generation: ")
                print(response, flush=True)
                
                passed, test_log = self.data.evaluate_sample_io(
                    item,
                    code,
                    self.language
                )

                if passed:
                    break

            # got a code that passed all sample test cases
            if passed:
                break

        if self.track:
            if passed:
                for i in range(len(tracked)):
                    tracked[i]['passed'] = True
            filename = f"./outputs/trajectory/{self.track}.jsonl"
            directory = os.path.dirname(filename)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)
            with open(filename, "a") as file:
                for entry in tracked:
                    json.dump(entry, file)
                    file.write("\n")

        print("________________________\n\n", flush=True)
        return code, pr_tok, com_tok
