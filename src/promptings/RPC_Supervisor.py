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
from models.ModelFactory import ModelFactory
from Datasets.Dataset import Dataset
from Datasets.APPSDataset import APPSDataset, APPSTrainDataset
from Datasets.MBPPDataset import MBPPDataset
from Datasets.XCodeDataset import XCodeDataset
from Datasets.XCodeDataset import XCodeEasyDataset
from Datasets.XCodeDataset import XCodeSmallDataset
from Datasets.XCodeDataset import XCodeTrainDataset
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


class RPC_Supervisor(BaseStrategy):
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

        self.verifier = ModelFactory.get_model_class("DeepSeekV3")()

    def xml_to_dict(self, element):
        result = {}
        for child in element:
            child_data = self.xml_to_dict(child) if list(child) else child.text
            if child.tag in result:
                if isinstance(result[child.tag], list):
                    result[child.tag].append(child_data)
                else:
                    result[child.tag] = [result[child.tag], child_data]
            else:
                result[child.tag] = child_data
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
        # 정확히 <reason ...>...</reason>만 매칭 (뒤에 s가 붙은 <reasons>는 매칭하지 않음)
        def cdata_wrap(match):
            inner = match.group(2)
            if inner.strip().startswith("<![CDATA[") and inner.strip().endswith("]]>"):
                return match.group(0)
            return f"{match.group(1)}<![CDATA[{inner}]]></{tag}>"
        # (?<!s) : s로 끝나지 않는 <tag ...>만 매칭
        pattern = fr'(<{tag}(?!s)[^>]*>)(.*?)(</{tag}>)'
        return re.sub(pattern, cdata_wrap, text, flags=re.DOTALL)

    @staticmethod
    def get_sample_io_str(sample_io: any) -> str:
        if len(sample_io) > 0:
            if type(sample_io[0]) == str:
                return "\n".join(sample_io)
            if type(sample_io[0]) == dict:
                return "\n".join([f"Input:\n{io['input']}\nExpected output:\n{io['output'][0]}" for io in sample_io])
        return sample_io

    def run_single_pass(self, item: dict):
        print("", flush=True)
        
        # Failures
        item['ret_fail'] = item.get('ret_fail', 0)
        item['conf_fail'] = item.get('conf_fail', 0)

        # agent_io: one row per agent, with both attempt0 and pass attempt outputs
        agent_io = {
            "Retrieval": {"agent": "Retrieval", "input": None, "input_feedback": None, "output_attempt0": None, "output": None, "modified": False},
            "Planning": {"agent": "Planning", "input": None, "input_feedback": None, "output_attempt0": None, "output": None, "modified": False},
            "Coding": {"agent": "Coding", "input": None, "input_feedback": None, "output_attempt0": None, "output": None, "modified": False},
        }
        verifier_io = []  # Store all verifier attempts
        suggestions = {"Retrieval": "", "Planning": "", "Coding": ""}
        last_responsible_agents = []
        responsible_agents = []
        code = ""
        planning = ""
        algorithm_prompt = ""
        prev_agent_outputs = {"Retrieval": "", "Planning": "", "Coding": "", "example_problem": "", "example_planning": ""}
        prev_agent_suggestions = {"Retrieval": "", "Planning": "", "Coding": ""}
        pass_attempt = None
        
        attempts = 2
        for attempt in range(attempts):
            # 1. Retrieval
            if not last_responsible_agents or "Retrieval" in last_responsible_agents:
                input_kb_exemplars = [
                    {
                        "role": "user",
                        "content": f"""Given a problem, provide relevant problems then identify the algorithm behind it and also explain the tutorial of the algorithm.\n# Problem:\n{self.data.get_prompt(item)}\n\n# Exemplars:\nRecall {mapping[self.k]} relevant and distinct problems (different from problem mentioned above). For each problem,\n1. describe it\n2. generate {self.language} code step by step to solve that problem\n3. finally generate a planning to solve that problem\n\n# Algorithm:\n\n----------------\nImportant:\nYour response must follow the following xml format-\n\n<root>\n<problem>\n# Recall {mapping[self.k]} relevant and distinct problems (different from problem mentioned above). Write each problem in the following format.\n<description>\n# Describe the problem.\n</description>\n<code>\n# Let's think step by step to solve this problem in {self.language} programming language.\n</code>\n<planning>\n# Planning to solve this problem.\n</planning>\n</problem>\n\n# similarly add more problems here...\n\n<algorithm>\n# Identify the algorithm (Brute-force, Dynamic Programming, Divide-and-conquer, Greedy, Backtracking, Recursive, Binary search, and so on) that needs to be used to solve the original problem.\n# Write a useful tutorial about the above mentioned algorithms. Provide a high level generic tutorial for solving this types of problem. Do not generate code.\n</algorithm>\n</root>\n"""
                    }
                ]
                
                retrieval_context = (
                    f"## Previous Algorithm Analysis\n{prev_agent_outputs['Retrieval']}\n\n"
                    f"## Feedback for Improvement\n{prev_agent_suggestions['Retrieval']}\n\n"
                )
                input_kb_exemplars_feedback = [
                    {
                        "role": "user",
                        "content": f"""Given a problem, identify the algorithm (Brute-force, Dynamic Programming, Divide-and-conquer, Greedy, Backtracking, Recursive, Binary search, and so on) behind it and provide a high-level, generic tutorial for solving such types of problems. Do not generate code.\nPlease refer to the previous algorithm analysis and feedback, and generate the **corrected algorithm explanation** for the following problem. Ensure it's similar in length to the previous algorithm analysis.\n\n# Problem:\n{self.data.get_prompt(item)}\n\n{retrieval_context}\n## Corrected Algorithm:\n"""
                    }
                ]

                print("\n###############################################################")
                print("######################## Retrieval Agent ######################")
                print("###############################################################")
                print("\n\n_______________________________________________________")
                print("Input for knowledge base and exemplars: ")
                print(input_kb_exemplars[0]['content'], flush=True)

                if "Retrieval" in responsible_agents:
                    response, pr_tok, com_tok = self.gen_retrieval(
                        processed_input=input_kb_exemplars_feedback,
                        with_lora=False
                    )
                    agent_io["Retrieval"]["modified"] = True
                else:
                    response, pr_tok, com_tok = self.gen_retrieval(
                        processed_input=input_kb_exemplars
                    )
                # Store input and outputs in agent_io
                if attempt == 0:
                    agent_io["Retrieval"]["input"] = input_kb_exemplars
                    agent_io["Retrieval"]["output_attempt0"] = response
                else:
                    agent_io["Retrieval"]["input_feedback"] = input_kb_exemplars_feedback
                agent_io["Retrieval"]["output"] = response

                item['api_calls'] = item.get('api_calls', 0) + 1

                if attempt == 0:
                    try:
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
                    if 'algorithm' in response:
                        algorithm_prompt = f"## Relevant Algorithm to solve the next problem:\n{response['algorithm']}"
                        prev_agent_outputs["Retrieval"] = response["algorithm"]
                    elif 'root' in response and 'algorithm' in response['root']:
                        algorithm_prompt = f"## Relevant Algorithm to solve the next problem:\n{response['root']['algorithm']}"
                        prev_agent_outputs["Retrieval"] = response['root']['algorithm']

                    if type(self.data) == XCodeDataset or type(self.data) == XCodeTrainDataset:
                        num_samples = len(item['sample_inputs'])
                        item['sample_io'] = []
                        for i in range(num_samples):
                            item['sample_io'].append({
                                "input": item['sample_inputs'][i],
                                "output": [item['sample_outputs'][i]]
                            })
                    sample_io_prompt = f"## Sample Test cases: \n{self.get_sample_io_str(item['sample_io'])}\n"
                    plannings = []
                    example = response["problem"][0]
                    example_no = 1
                    prev_agent_outputs["example_problem"] = example["description"]
                    prev_agent_outputs["example_planning"] = example["planning"]
                else:
                    response = self.trim_text(response, "## Corrected Algorithm Explanation:")
                    response = self.trim_text(response, "## Corrected Algorithm Explanation")
                    prev_agent_outputs["Retrieval"] = response
                    algorithm_prompt = f"## Relevant Algorithm to solve the next problem:\n{response}"

            # 2. Planning
            if not last_responsible_agents or "Planning" in last_responsible_agents or "Retrieval" in last_responsible_agents:
                # example_problem, example_planning 재사용
                example_problem = prev_agent_outputs["example_problem"]
                example_planning = prev_agent_outputs["example_planning"]

                input_for_problem_planning = [
                    {
                        "role": "user",
                        "content": f"Given a competitive programming problem generate a concrete planning to solve the problem.\n# Problem:\n{example_problem}\n# Planning:\n{example_planning}\n{algorithm_prompt}\n## Problem to be solved:\n{self.data.get_prompt(item)}\n{sample_io_prompt}\n## Planning:\n\n----------------\nImportant: You should give only the planning to solve the problem. Do not add extra explanation or words."
                    }
                ]
                planning_context = (
                    f"## Previous Planning\n{prev_agent_outputs['Planning']}\n\n"
                    f"## Feedback for Improvement\n{prev_agent_suggestions['Planning']}\n\n"
                )
                
                input_for_problem_planning_feedback = [
                    {
                        "role": "user",
                        "content": f"Given a competitive programming problem generate a concrete planning to solve the problem.\nPlease refer to the previous planning and feedback, and generate the **corrected planning** for the following problem.\n\n{algorithm_prompt}\n## Problem to be solved:\n{self.data.get_prompt(item)}\n{sample_io_prompt}\n{planning_context}## Corrected Planning:\n\n----------------\nImportant: You should give only the planning to solve the problem. Do not add extra explanation or words."
                    }
                ]

                print("\n###############################################################")
                print("########################## Planning Agent ######################")
                print("################################################################")
                print("\n\n________________________")
                print(
                    f"Input for our problem planning using example: {attempt + 1}: ")
                print(input_for_problem_planning[0]['content'], flush=True)

                if "Planning" in responsible_agents:
                    planning, pr_tok_1, com_tok_1 = self.gen_planning(
                        input_for_problem_planning_feedback,
                        with_lora=False
                    )
                    agent_io["Planning"]["modified"] = True
                else:
                    planning, pr_tok_1, com_tok_1 = self.gen_planning(
                        input_for_problem_planning
                    )

                print("\n\n________________________")
                print("Response from our problem planning: ")
                print(planning, flush=True)

                # Store input and outputs in agent_io
                agent_io["Planning"]["input"] = input_for_problem_planning
                if attempt == 0:
                    agent_io["Planning"]["output_attempt0"] = planning
                else:
                    agent_io["Planning"]["input_feedback"] = input_for_problem_planning_feedback
                agent_io["Planning"]["output"] = planning
                item['api_calls'] += 1
                prev_agent_outputs["Planning"] = planning

            # 3. Coding
            if type(self.data) == APPSDataset or type(self.data) == CodeContestDataset or type(self.data) == XCodeDataset or type(self.data) == XCodeEasyDataset or type(self.data) == XCodeSmallDataset or type(self.data) == XCodeTrainDataset or type(self.data) == XCodeTrainEasyDataset or type(self.data) == APPSTrainDataset or type(self.data) == CodeContestTrainDataset:
                std_input_prompt = "## Note: Strictly follow the input and output format. The input should be taken from Standard input and output should be given to standard output. If you are writing a function then after the function definition take input using `input()` function then call the function with specified parameters and finally print the output of the function. Do not add extra print statement otherwise it will failed the test cases."
            else:
                std_input_prompt = ""

            input_for_final_code_generation = [
                {
                    "role": "user",
                    "content": f"Given a competitive programming problem generate {self.language} code to solve the problem.\n{algorithm_prompt}\n## Problem to be solved:\n{self.data.get_prompt(item)}\n## Planning:\n{planning}\n{sample_io_prompt}\n## Let's think step by step.\n\n----------------\nImportant:\n{std_input_prompt}\n## Your response must contain only the {self.language} code to solve this problem. Do not add extra explanation or words."
                }
            ]

            coding_context = (
                f"## Previous Code\n```{prev_agent_outputs['Coding']}```\n\n"
                f"## Feedback for Improvement\n{prev_agent_suggestions['Coding']}\n\n"
            )
            input_for_final_code_generation_feedback = [
                {
                    "role": "user",
                    "content": f"Given a competitive programming problem generate {self.language} code to solve the problem.\nPlease refer to the previous code and feedback, and generate the **corrected code** for the following problem.\n\n{algorithm_prompt}\n## Problem to be solved:\n{self.data.get_prompt(item)}\n\n## Planning:\n{planning}\n{sample_io_prompt}\n{coding_context}## Corrected Code:\n\n----------------\nImportant:\n{std_input_prompt}\n## Your response must contain only the {self.language} code to solve this problem. Do not add extra explanation or words."
                }
            ]


            print("\n###############################################################")
            print("######################## Coding Agent ##########################")
            print("################################################################")
            print("\n\n________________________")
            print("Input for final code generation: ")
            print(input_for_final_code_generation[0]['content'], flush=True)

            if "Coding" in responsible_agents:
                code, pr_tok_1, com_tok_1 = self.gen_coding(
                    input_for_final_code_generation_feedback,
                    with_lora=False
                )
                agent_io["Coding"]["modified"] = True
            else:
                code, pr_tok_1, com_tok_1 = self.gen_coding(
                    input_for_final_code_generation
                )

            # Store input and outputs in agent_io
            agent_io["Coding"]["input"] = input_for_final_code_generation
            if attempt == 0:
                agent_io["Coding"]["output_attempt0"] = code
            else:
                agent_io["Coding"]["input_feedback"] = input_for_final_code_generation_feedback
            agent_io["Coding"]["output"] = code
            item['api_calls'] += 1
            # code = self.parse_code(code)
            
            class TimeoutException(Exception):
                pass

            def handler(signum, frame):
                raise TimeoutException()

            signal.signal(signal.SIGALRM, handler)
            signal.alarm(120)  # 60초 후 timeout

            try:
                code = self.parse_code(code)
            except TimeoutException:
                print("parse_code timeout!")
                code = ""  # 혹은 적절한 fallback
                break
            finally:
                signal.alarm(0)  # 알람 해제
                
            prev_agent_outputs["Coding"] = code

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
                if attempt != 0:
                    print("#############################################################")
                    print("##### Modification Success in Attempt ", attempt + 1, " #####")
                    print("#############################################################")
                else:
                    print("#############################################################")
                    print("############ Sample Passed without Modification ############")
                    print("#############################################################")
                if self.track:
                    filename = f"./outputs/trajectory/{self.track}.jsonl"
                    directory = os.path.dirname(filename)
                    if directory and not os.path.exists(directory):
                        os.makedirs(directory)
                    with open(filename, "a") as file:
                        for agent in ["Retrieval", "Planning", "Coding"]:
                            row = agent_io[agent]
                            # Only log if at least one output exists
                            if row["output_attempt0"] is not None or row["output"] is not None:
                                json.dump(row, file)
                                file.write("\n")
                        for vrow in verifier_io:
                            json.dump(vrow, file)
                            file.write("\n")
                
                return code, pr_tok, com_tok
            
            elif not passed and attempt == attempts - 1:
                print("#############################################################")
                print("###################### Final Failed #########################")
                print("#############################################################")
                return code, pr_tok, com_tok
            
            # 4. Verifier
            # verification_prompt = [
            #     {
            #         "role": "user",
            #         "content": f"""You are an expert verifier in a multi-agent code generation system.\n\nA competitive programming problem was solved by three agents:\n1. **Retrieval Agent**: Retrieved the most relevant algorithmic idea or method.\n2. **Planning Agent**: Designed a step-by-step plan to solve the problem using the retrieved algorithm.\n3. **Coding Agent**: Wrote the final code in {self.language} based on the given plan.\n\nHowever, the final code **failed to pass the sample test cases**.\n\nYour task is to carefully review the entire generation process and **identify which agent(s) might have made a mistake**.\nThen, **provide targeted feedback** for the agent(s) that need revision, including suggested improvements or corrections.\n\n## Problem Description:\n{self.data.get_prompt(item)}\n\n## Retrieved Algorithm:\n{algorithm_prompt}\n\n## Original Plan:\n{planning}\n\n## Generated Code:\n```\n{code}\n```\n\n## Test Log:\n{test_log}\n\n----------------\nImportant:\n\n## If a mistake in a later stage (e.g., Planning or Coding) was actually caused by a flawed output from an earlier agent (e.g., Retrieval or Planning), you MUST attribute the responsibility only to the earlier agent.\nFor example:\n- If the plan fails because the retrieved algorithm was incorrect, then Retrieval is the responsible agent, not Planning.\n- If the code fails due to flaws in the plan, then Planning is responsible, not Coding.\n\n## Your output MUST follow this strict XML format. Generate only one '<reason>' and one '<suggestion>' for each '<agent>'.\n<root>\n  <responsible_agents>\n    <agent>Retrieval</agent> <!-- Or Planning / Coding / Multiple entries allowed -->\n  </responsible_agents>\n  <reasons>\n    <reason>Explain why this agent was responsible.</reason>\n    <!-- Multiple <reason> elements allowed -->\n  </reasons>\n  <suggestions>\n    <!-- ⚠️ Only include suggestions for the agents listed in <responsible_agents> -->\n    <suggestion target=\"Retrieval\">Suggest improvement for Retrieval Agent.</suggestion>\n    <suggestion target=\"Planning\">Suggest improvement for Planning Agent.</suggestion>\n    <suggestion target=\"Coding\">Suggest improvement for Coding Agent.</suggestion>\n  </suggestions>\n</root>\n""",
            #     }
            # ]
            
            verification_problem_desc = (
                self.data.get_prompt_simple(item)
                if isinstance(self.data, (XCodeDataset, XCodeEasyDataset, XCodeSmallDataset, XCodeTrainDataset, XCodeTrainEasyDataset))
                else self.data.get_prompt(item)
            )
            
            verification_algorithm = (
                response['algorithm']
                if attempt == 0
                else prev_agent_outputs['Retrieval']
            )
            
            verification_prompt = [
                {
                    "role": "user",
                    "content": f"""You are an expert verifier in a multi-agent code generation system.
The final code failed to pass the sample test cases.
Your task is to carefully review the retrieved algorithm, plan, and code. Identify which part(s) were incorrect, and provide specific suggestions for improvement. Only include agents responsible for the mistake.

# Problem Description:
{verification_problem_desc}

# Retrieved Algorithm:
{verification_algorithm}

# Original Plan:
{planning}

# Generated Code:
```
{code}
```

# Test Log:
{test_log}

----------------
Important:
- If a mistake in a later stage (e.g., Planning or Coding) was actually caused by a flawed output from an earlier stage (e.g., Retrieval or Planning), you MUST attribute the responsibility to the earlier one.
- For example: If the code fails because the plan was incorrect → **Planning** is responsible, not Coding.

- Your output MUST follow this strict XML format:
<root>
  <responsible_agents>
    <agent>Planning</agent> <!-- Or Retrieval / Coding / Multiple entries allowed -->
  </responsible_agents>
  <reasons>
    <reason>Explain why this agent was responsible.</reason>
  </reasons>
  <suggestions>
    <!-- Only include suggestions for the agents listed in <responsible_agents> -->
    <suggestion target=\"Retrieval\">Suggest improvement for Retrieval Agent.</suggestion>
    <suggestion target=\"Planning\">Suggest improvement for Planning Agent.</suggestion>
    <suggestion target=\"Coding\">Suggest improvement for Coding Agent.</suggestion>
  </suggestions>
</root>

"""
                }
            ]

            print("\n###############################################################")
            print("######################## Verifier ############################")
            print("################################################################")
            
            print("Verification Prompt:")
            print(verification_prompt[0]['content'], flush=True)

            verification_response, pr_tok_1, com_tok_1 = self.verifier.prompt(
                processed_input=verification_prompt
            )

            # Store verifier I/O for every attempt
            verifier_io.append({
                "agent": "Verifier",
                "attempt": attempt,
                "input": verification_prompt,
                "output": verification_response
            })

            print(verification_response, flush=True)

            verification_response = self.replace_tag(verification_response, 'reason')
            verification_response = self.replace_tag(verification_response, 'suggestion')
            verification_response = self.replace_tag(verification_response, 'agent')
            verifier_dict = self.parse_xml(verification_response)

            responsible_agents = verifier_dict.get("responsible_agents", {}).get("agent", [])
            if isinstance(responsible_agents, str):
                responsible_agents = [responsible_agents]

            reasons = verifier_dict.get("reasons", {}).get("reason", [])
            if isinstance(reasons, str):
                reasons = [reasons]

            suggestions_data = verifier_dict.get("suggestions", {}).get("suggestion", [])
            if isinstance(suggestions_data, dict):
                suggestions_data = [suggestions_data]
            elif isinstance(suggestions_data, str):
                suggestions_data = [{"#text": suggestions_data}]
            agent_suggestions = {}
            def strip_cdata(text):
                text = text.strip()
                if text.startswith('<![CDATA[') and text.endswith(']]>'):
                    return text[9:-3].strip()
                return text

            suggestion_pattern = r'<suggestion\s+target="([^"]+)">(.*?)</suggestion>'
            matches = re.findall(suggestion_pattern, verification_response, re.DOTALL)
            for target, suggestion_text in matches:
                suggestion_text = strip_cdata(suggestion_text)
                if target in agent_suggestions:
                    agent_suggestions[target] += "\n" + suggestion_text
                else:
                    agent_suggestions[target] = suggestion_text
            for agent in ["Retrieval", "Planning", "Coding"]:
                if agent in agent_suggestions:
                    suggestions[agent] = agent_suggestions[agent]
                    prev_agent_suggestions[agent] = agent_suggestions[agent]
            # 가장 앞 단계 responsible agent만 남기기
            agent_order = ["Retrieval", "Planning", "Coding"]
            min_idx = len(agent_order)
            for agent in responsible_agents:
                if agent in agent_order:
                    idx = agent_order.index(agent)
                    if idx < min_idx:
                        min_idx = idx
            if min_idx < len(agent_order):
                last_responsible_agents = [agent_order[min_idx]]
            else:
                last_responsible_agents = []
            # Verifier output을 기존처럼 출력
            print("\n>>> Responsible Agents:", responsible_agents)
            print(">>> Reasons:")
            for r in reasons:
                print("-", r)
            print(">>> Suggestions:")
            for agent in responsible_agents:
                if agent in agent_suggestions:
                    print(f"- [{agent}] {agent_suggestions[agent]}")
        
        print("________________________\n\n", flush=True)
        return code, pr_tok, com_tok