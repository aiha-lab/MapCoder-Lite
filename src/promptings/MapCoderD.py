from typing import List
import time
import os
import json
import re
from .Base import BaseStrategy

class MapCoderD(BaseStrategy):
    def __init__(
        self,
        t: int = 5,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.t = t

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

    def run_single_pass(self, item: dict):
        if self.track:
            self.t = 3
        
        print("", flush=True)

        # Initialize metrics
        item['debug_time'] = item.get('debug_time', 0)
        item['debug_pr_tokens'] = item.get('debug_prompt_tokens', 0)
        item['debug_comp_tokens'] = item.get('debug_comp_tokens', 0)
        item['api_calls'] = item.get('api_calls', 0)
        
        tracked = []

        # Get the initial code from the item
        code = self.parse_code(item['code_output'])
        planning = item.get('planning', '')  # Get planning if it exists
        algorithm_prompt = item.get('algorithm', '')  # Get algorithm if it exists

        # Determine the input/output format prompt based on dataset type
        if type(self.data).__name__ in ['APPSDataset', 'CodeContestDataset', 'CodeContestTrainDataset', 
                                      'XCodeDataset', 'XCodeTrainDataset']:
            std_input_prompt = "## Note: Strictly follow the input and output format. The input should be taken from Standard input and output should be given to standard output. If you are writing a function then after the function definition take input using `input()` function then call the function with specified parameters and finally print the output of the function. Do not add extra print statement otherwise it will failed the test cases."
        else:
            std_input_prompt = ""

        response = f"## Planning: {planning}\n## Code:\n```\n{code}\n```"
        passed = False

        # Start debugging loop
        for i in range(1, self.t + 1):
            passed, test_log = self.data.evaluate_sample_io(
                item,
                code,
                self.language
            )

            if passed:
                break
            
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

            code = self.parse_code(response)

            print("\n\n________________________")
            print("Response from improving code generation: ")
            print(response, flush=True)

        if self.track:
            if passed:
                for i in range(len(tracked)):
                    tracked[i]['passed'] = True
            filename = f"./outputs/trajectory/tracked_{self.track}.jsonl"
            directory = os.path.dirname(filename)
            if directory and not os.path.exists(directory):
                os.makedirs(directory)
            with open(filename, "a") as file:
                for entry in tracked:
                    json.dump(entry, file)
                    file.write("\n")

        print("________________________\n\n", flush=True)
        return code, item['debug_pr_tokens'], item['debug_comp_tokens'] 