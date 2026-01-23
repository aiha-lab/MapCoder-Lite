import csv
import json

# CSV 파일 경로 설정
csv_file_path = './outputs/Mistral-Qwen-Mistral-Mistral-MapCoder-HumanEval-Python3-0-1.csv'  # CSV 파일 경로
jsonl_file_path = './outputs/Mistral-Qwen-Mistral-Mistral-MapCoder-HumanEval-Python3-0-1-0.jsonl'  # 저장할 JSONL 파일 경로

# CSV를 JSONL로 변환하는 함수
def csv_to_jsonl(csv_file, jsonl_file):
    with open(csv_file, 'r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)  # 각 행을 딕셔너리 형태로 읽음

        with open(jsonl_file, 'w', encoding='utf-8') as jsonlfile:
            for row in reader:
                json.dump(row, jsonlfile)  # JSON 형식으로 변환
                jsonlfile.write('\n')  # 한 줄씩 JSONL에 기록

# 변환 실행
csv_to_jsonl(csv_file_path, jsonl_file_path)

print(f"CSV 파일이 '{jsonl_file_path}'로 변환되었습니다.")
