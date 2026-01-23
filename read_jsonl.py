import json

# JSONL 파일 경로 설정
# file_path = './outputs/Qwen7B-Qwen7B-Qwen7B-Qwen7B-MapCoderRPC-xCodeEval-Python3-0-1.jsonl'
# file_path = './outputs/MapCoderRPC/Qwen7B-Qwen7B-Qwen7B-Qwen7B-MapCoderRPC-xCodeEval-Python3-0-1-2.jsonl'
# file_path = './outputs/MapCoderRPC/xCodeEval/Qwen7BFTRet-Qwen7B-Qwen7B-Qwen7B-MapCoderRPC-xCodeEval-Python3-0-1.jsonl'
file_path = './outputs/MapCoder/xCodeEval/Qwen7BFTRet2-Qwen7B-Qwen7B-Qwen7B-MapCoder-xCodeEval-Python3-0-1.jsonl'

total_tasks = 0
solved_tasks = 0

# 파일을 열고 각 줄을 처리
with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
        # 각 줄을 JSON 객체로 변환
        data = json.loads(line)
        
        # task_id와 is_solved 값 출력
        task_id = data.get('task_id')
        is_solved = data.get('is_solved')
        
        print(f"task_id: {task_id}, is_solved: {is_solved}")
        
        # 총 문제 수 및 해결된 문제 수 카운트
        total_tasks += 1
        if is_solved:
            solved_tasks += 1

# 정확도 계산
if total_tasks > 0:
    accuracy = solved_tasks / total_tasks * 100
    print(f"\nAccuracy: {accuracy:.2f}% ({solved_tasks}/{total_tasks} solved)")
else:
    print("No tasks found in the file.")