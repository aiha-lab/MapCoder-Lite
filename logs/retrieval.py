import re

def extract_responses(file_path):
    """Extract text between the specified markers from the log file."""
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # Define the pattern
    start_marker = "_______________________________________________________\nResponse from knowledge base and exemplars: "
    end_marker = "################"
    
    # Find all matches using regex
    pattern = f'{re.escape(start_marker)}(.*?){re.escape(end_marker)}'
    matches = re.findall(pattern, content, re.DOTALL)  # re.DOTALL allows matching across multiple lines
    
    return matches

# Process the file
file_path = "log_32b_easy.txt"
output_file = "ret_32b_easy.txt"

try:
    # Extract responses
    responses = extract_responses(file_path)
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, response in enumerate(responses, 1):
            f.write(f"Response {i}:\n")
            f.write("="*50 + "\n")
            f.write(response.strip() + "\n\n")
    
    print(f"Successfully extracted {len(responses)} responses to {output_file}")

except FileNotFoundError:
    print(f"Error: File {file_path} not found")
except Exception as e:
    print(f"Error occurred: {str(e)}")
