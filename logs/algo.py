import re

def extract_and_save_algorithms(input_file, output_file):
    # Read the file
    with open(input_file, 'r', encoding='utf-8') as file:
        content = file.read()

    # Find all occurrences using regex
    pattern = r'Response from knowledge base and exemplars: .*?<algorithm><!\[CDATA\[(.*?)\]\]'
    matches = re.findall(pattern, content, re.DOTALL)

    # Save to new file
    with open(output_file, 'w', encoding='utf-8') as out_file:
        for i, match in enumerate(matches, 1):
            # Write to file with clear separation between algorithms
            out_file.write(f"Algorithm {i}:\n")
            out_file.write("="*50 + "\n")  # Separator line
            out_file.write(match.strip() + "\n\n")  # Add extra newline for readability
            
            # Also print to console for verification
            print(f"\nAlgorithm {i} extracted and saved.")

    print(f"\nTotal {len(matches)} algorithms extracted and saved to {output_file}")

# File paths
input_file = "log_7bftret2_easy.txt"
output_file = "log_7bftret2_easy_algo.txt"

# Run the extraction and saving
extract_and_save_algorithms(input_file, output_file)
