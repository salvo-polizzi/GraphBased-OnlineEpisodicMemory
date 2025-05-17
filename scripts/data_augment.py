import os
import re
import logging
import csv
import openai
import argparse
import json

from graph_encoders import graph_txt_to_nx, incident_encoder 

global PROMPT_INTRO
PROMPT_INTRO = """
CONTEXT:
You are an AI assistant generating training data for a Natural Language Query (NLQ) model performing egocentric video analysis. Your goal is to create a realistic, first-person question based on a single action described in an action scene graph.

INPUT:
You will be provided with a SINGLE action scene graph, G(i), describing one action performed by the camera wearer (CW). The graph includes:
- Nodes: CW, an action verb, potentially a direct object, potentially body parts/tools (connected via 'with' or 'in'), potentially locations (connected via 'on', 'in', 'from', 'under').
- Connections: Relationships between nodes.
- Temporal Window: PRE frame (start), PNR frame, and POST frame (end) numbers for this specific action.

YOUR TASK:
Based ONLY on the information present in the provided action scene graph G(i):
1.  **Formulate ONE natural language question** from the perspective of the camera wearer ("I").
2.  The question MUST be directly answerable by observing the action described in THIS graph G(i).
3.  **The question MUST strictly follow one of these templates, derived from feasible Ego4D query types, if the required components exist in the graph:**
    *   **Template A (Object-Action):** "What [Direct Object] did I [Action Verb]?"
        *(Use only if the graph contains both an Action Verb and a Direct Object)*
    *   **Template B (Action-Location):** "Where did I [Action Verb] the [Direct Object]?"
        *(Use only if the graph contains an Action Verb, a Direct Object, AND a location connection like 'on', 'in', 'from', 'under')*
    *   **Template D (Simple Action):** "What did I [Action Verb]?"
        *(Use as a fallback if neither Template A nor B fits, or if there's no Direct Object)*
4.  **Select the most specific template possible** (Prefer A or B over D if applicable).
5.  **Do NOT** create questions that:
    *   Require memory of events outside this specific action.
    *   Require context from other actions described in different graphs.
    *   Ask about object states, quantities, instruments ('with'), or relationships not explicitly defined by the chosen template structure and graph connections relevant to that template (Action Verb, Direct Object, Location).
    *   Refer to specific people other than "I".
    *   Deviate from the exact wording structure of the chosen template (A, B, or D).
6.  Identify the **start_frame** and **end_frame** for the temporal window where the answer to your question is visible. These MUST correspond exactly to the PRE and POST frame numbers provided in the input graph G(i).

OUTPUT FORMAT:
Provide your response as a SINGLE JSON object with the following structure:
{
  "question": "Your generated natural language question following Template A, B, or D.",
  "start_frame": PRE_FRAME_NUMBER_FROM_GRAPH,
  "end_frame": POST_FRAME_NUMBER_FROM_GRAPH
}

EXAMPLE INPUT GRAPH (Illustrative 1):
G(13):
G describes a graph among CW, clean, cloth, table.
In this graph:
CW is connected to clean (action).
clean is connected to cloth (with), table (direct object).
(PRE frame=1143, PNR frame=1152, POST frame=1162)

EXAMPLE OUTPUT JSON (Using Template A, as B and C are not applicable from the list):
{
  "question": "What table did I clean?",
  "start_frame": 1143,
  "end_frame": 1162
}

EXAMPLE INPUT GRAPH (Illustrative 2):
G(14):
G describes a graph among CW, drop, table, cloth.
In this graph:
CW is connected to drop (action).
drop is connected to table (on), cloth (direct object).
(PRE frame=1496, PNR frame=1499, POST frame=1507)

EXAMPLE OUTPUT JSON (Using Template B):
{
  "question": "Where did I drop the cloth?",
  "start_frame": 1496,
  "end_frame": 1507
}
"""

openai = openai.OpenAI(
    api_key="sk-54ad2244922b48c5ad34aff0fb1e1228",
    base_url="https://api.deepseek.com",
    timeout=120  # Increased timeout to allow for longer processing
)

def append_to_json_list_file(filename, new_object):
    """
    Append a new object to a JSON file containing a single list.
    Creates the file with an empty list if it doesn't exist.
    
    Args:
        filename (str): Path to the JSON file
        new_object (any): The object to append to the list
    """
    # Initialize empty list if file doesn't exist
    if not os.path.exists(filename):
        data = []
        with open(filename, 'w') as f:
            json.dump(data, f)
    
    # Read existing list
    try:
        with open(filename, 'r') as f:
            data = json.load(f)
            # Ensure data is a list
            if not isinstance(data, list):
                data = []
    except json.JSONDecodeError:
        # Handle empty or corrupt file
        data = []
    
    # Append the new object
    if new_object in data:
        return
    data.append(new_object)
    
    # Write back to file
    with open(filename, 'w') as f:
        json.dump(data, f)

def parse_nlq_response(response_text):
    """
    Parse a language model's response to the Ego4D NLQ prompt.
    
    Args:
        response_text (str): The full text response from the language model
        
    Returns:
        dict: A dictionary containing the extracted question, start_frame, and end_frame
              or an error message if parsing fails
    """
    try:
        # First, try to find a JSON object in the response using regex
        json_pattern = r'\{(?:[^{}]|(?R))*\}'
        json_matches = re.findall(r'\{(?:[^{}]|(?:\{(?:[^{}]|(?:\{[^{}]*\}))*\}))*\}', response_text)
        
        # Alternative approach: find content between curly braces
        if not json_matches:
            match = re.search(r'\{[\s\S]*?\}', response_text)
            if match:
                json_matches = [match.group(0)]
        
        # If we found potential JSON objects, try to parse each one
        for json_str in json_matches:
            try:
                data = json.loads(json_str)
                # Check if this JSON has the expected fields
                if 'question' in data and ('start_frame' in data or 'end_frame' in data):
                    return {
                        'question': data.get('question', ''),
                        'start_frame': data.get('start_frame'),
                        'end_frame': data.get('end_frame')
                    }
            except json.JSONDecodeError:
                continue
        
        # If no valid JSON was found with regex, try another approach
        # Look for specific key-value pairs in the text
        question_match = re.search(r'"question":\s*"([^"]*)"', response_text)
        start_frame_match = re.search(r'"start_frame":\s*(\d+)', response_text)
        end_frame_match = re.search(r'"end_frame":\s*(\d+)', response_text)
        
        if question_match and (start_frame_match or end_frame_match):
            return {
                'question': question_match.group(1) if question_match else '',
                'start_frame': int(start_frame_match.group(1)) if start_frame_match else None,
                'end_frame': int(end_frame_match.group(1)) if end_frame_match else None
            }
        
        # If we still can't find structured data, look for patterns in the text
        # that might indicate the information we need
        lines = response_text.split('\n')
        result = {'question': '', 'start_frame': None, 'end_frame': None}
        
        for line in lines:
            line = line.strip()
            if 'question' in line.lower() and ':' in line:
                possible_question = line.split(':', 1)[1].strip().strip('"\'')
                if possible_question:
                    result['question'] = possible_question
            
            if 'start_frame' in line.lower() and ':' in line:
                try:
                    result['start_frame'] = int(re.search(r'(\d+)', line.split(':', 1)[1]).group(1))
                except (ValueError, AttributeError):
                    pass
            
            if 'end_frame' in line.lower() and ':' in line:
                try:
                    result['end_frame'] = int(re.search(r'(\d+)', line.split(':', 1)[1]).group(1))
                except (ValueError, AttributeError):
                    pass
        
        if result['question'] and (result['start_frame'] is not None or result['end_frame'] is not None):
            return result
        
        # If we couldn't extract the data in a structured way, return an error
        return {'error': 'Could not parse response as JSON or extract required fields'}
    
    except Exception as e:
        return {'error': f'Error parsing response: {str(e)}'}

def process_nlq_response(response_text):
    result = parse_nlq_response(response_text)

    # Check if there was an error during parsing
    if 'error' in result:
        # Handle the error case
        print(f"Error: {result['error']}")
        # You might want to log the error, retry with a different approach,
        # or take other appropriate actions
        return None

    # Check if all required fields are present and valid
    if not result.get('question'):
        print("Error: Missing question in parsed result")
        return None

    if result.get('start_frame') is None:
        print("Error: Missing start_frame in parsed result")
        return None

    if result.get('end_frame') is None:
        print("Error: Missing end_frame in parsed result")
        return None

    # Validate that frames are integers and in the correct order
    if not isinstance(result['start_frame'], int) or not isinstance(result['end_frame'], int):
        print("Error: Frame numbers must be integers")
        return None

    if result['start_frame'] > result['end_frame']:
        print("Error: start_frame cannot be greater than end_frame")
        return None

    # If we passed all checks, the result is valid
    return result

def create_nlq_questions_from_graphs(graphs, filename):
    #new_bench = []
    graph_already_considered = []
    for i, row in enumerate(graphs):
        if row["graph_txt"] in graph_already_considered:
            continue
        prompt = PROMPT_INTRO
        g_txt = row["graph_txt"]
        G = graph_txt_to_nx(g_txt)
        prompt += f"\nGraph:\n\n{incident_encoder(G,i,row['pre'],row['pnr'],row['post'])}\n"
        prompt += "\nGenerate the JSON output based on the graph provided above.\n\n"

        # debug
        # print("Prompt:\n" + prompt)
        print("Graph: " + row["graph_txt"])
        try:
            # Use the standard OpenAI client directly
            completion = openai.chat.completions.create(
                model="deepseek-reasoner",
                messages=[
                    {"role": "user", "content": prompt},
                ],
                max_tokens=2000,
            )
            
            content = completion.choices[0].message.content
            # Uncomment for debugging
            print(f"Raw response:\n {content}")

            res = process_nlq_response(content)
            if res:
                res["video_uid"] = row["video_uid"]
                res["graph_index"] = i
                res["graph_txt"] = row["graph_txt"]
            append_to_json_list_file(filename, res)
            graph_already_considered.append(row["graph_txt"])

        except Exception as e:
            print(f"Error processing query: {e}")
            continue

if __name__ == '__main__':
    # Create parser with description
    parser = argparse.ArgumentParser(
        description='Process language model responses for Ego4D NLQ benchmark'
    )
    
    # Add required arguments
    parser.add_argument(
        '--csv_path',
        type=str,
        required=True,
        help='Path to the CSV file containing language model responses'
    )
    
    parser.add_argument(
        '--data_path',
        type=str,
        required=True,
        help='Path where the processed data should be written'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Validate CSV path
    if not os.path.isfile(args.csv_path):
        print(f"Error: CSV file not found at {args.csv_path}", file=sys.stderr)
    
    with open(f'{args.csv_path}', newline = '') as csvfile:
        reader = csv.DictReader(csvfile)
        bench = create_nlq_questions_from_graphs(reader, args.data_path)
