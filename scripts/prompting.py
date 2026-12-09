import logging
import csv
import json
import argparse
import re
import os
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
from graph_encoders import triplet_encoder, incident_encoder, get_name_objects, get_verb_object_pairs, get_triplets, get_incidents

logging.basicConfig(level=logging.INFO)

INTRO_TRIPLET_PROMPT = """
You are an assistant that answers questions in natural language about events that happened in a first-person video. You'll be provided with a sequence of graphs describing the actions retrieved from a first-person view video.

YOUR TASK:
Analyze the action scene graphs and identify up to 5 temporal windows where the query's answer might be visible, ordered by best match first.

DATA STRUCTURE:
The video is represented as triplet-style action scene graphs, where each relationship is a triplet:
- Each Graph represents a sequential action in the video 
- For each action, the graph consists of triplets (node1, relation, node2):
  * (CW, action, verb)
  * (verb, direct object, object)
  * (verb, with, tool)
  * (object1, relation, object2)
  * Each Graph has PRE, PNR, and POST frame numbers. The temporal window for an action spans from the PRE Frame to its POST Frame.

Review the video scene graphs carefully and provide:
1. Up to 5 possible answers, each containing:
   - start_frame (integer): where the relevant action begins
   - end_frame (integer): where the relevant action ends
   - reasoning (string): your explanation for why you chose these frames

YOUR RESPONSE MUST BE A JSON ARRAY OF OBJECTS:
[
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  ...
]

Include at least 1 prediction and at most 5 predictions, ordered from most likely to least likely.
"""

INTRO_INCIDENT_PROMPT = """
You are an assistant that answers questions in natural language about events that happened in a first-person video. You'll be provided with a sequence of graphs describing the actions retrieved from a first-person view video.

YOUR TASK:
Analyze the action scene graphs and identify up to 5 temporal windows where the query's answer might be visible, ordered by best match first.

DATA STRUCTURE:
The video is represented as incident-style action scene graphs, where each node is described with all its connections:
- Each Graph represents a sequential action in the video
- For each action, the graph lists:
  * The camera wearer (CW) node and its connections
  * Each object node and all nodes it connects to
  * Each frame has PRE, PNR, and POST frame numbers. The temporal window for an action spans from the PRE Frame to its POST Frame.

Review the video scene graphs carefully and provide:
1. Up to 5 possible answers, each containing:
   - start_frame (integer): where the relevant action begins
   - end_frame (integer): where the relevant action ends
   - reasoning (string): your explanation for why you chose these frames

YOUR RESPONSE MUST BE A JSON ARRAY OF OBJECTS:
[
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  ...
]

Include at least 1 prediction and at most 5 predictions, ordered from most likely to least likely.
"""

INTRO_TRIPLET_PROMPT_RAG = """
You are an assistant that answers questions in natural language about events that happened in a first-person video.
You will be provided with a **selection of action scene graphs, pre-filtered to be most relevant to the user's query from a larger video.**
These graphs represent specific actions and **may or may not contain the direct answer to the query.**

YOUR TASK:
Analyze **ONLY the provided action scene graphs** and identify up to 5 temporal windows where the query's answer might be visible, ordered by best match first.
**Focus your search strictly within the temporal windows of the graphs provided below.**

DATA STRUCTURE (for the provided graphs):
The video is represented as triplet-style action scene graphs, where each relationship is a triplet:
- Each Graph represents a sequential action in the video.
- For each action, the graph consists of triplets (node1, relation, node2):
  * (CW, action, verb)
  * (verb, direct object, object)
  * (verb, with, tool)
  * (object1, relation, object2)
  * Each Graph has PRE, PNR, and POST frame numbers. The temporal window for an action spans from the PRE Frame to its POST Frame.

Review the **provided scene graphs** carefully and provide:
1. Up to 5 possible answers, each containing:
   - start_frame (integer): where the relevant action begins
   - end_frame (integer): where the relevant action ends
   - reasoning (string): your explanation for why you chose these frames **based SOLELY on the provided graphs. If you believe the answer is not in these graphs, clearly state this in your reasoning for your best estimation.

YOUR RESPONSE MUST BE A JSON ARRAY OF OBJECTS:
[
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  ...
]

Include at least 1 prediction and at most 5 predictions, ordered from most likely to least likely.
"""

INTRO_INCIDENT_PROMPT_RAG = """
You are an assistant that answers questions in natural language about events that happened in a first-person video.
You will be provided with a **selection of action scene graphs, pre-filtered to be most relevant to the user's query from a larger video.**
These graphs represent specific actions and **may or may not contain the direct answer to the query.**

YOUR TASK:
Analyze **ONLY the provided action scene graphs** and identify up to 5 temporal windows where the query's answer might be visible, ordered by best match first.
**Focus your search strictly within the temporal windows of the graphs provided below.**

DATA STRUCTURE (for the provided graphs):
The video is represented as incident-style action scene graphs, where each node is described with all its connections:
- Each Graph represents a sequential action in the video.
- For each action, the graph lists:
  * The camera wearer (CW) node and its connections
  * Each object node and all nodes it connects to
  * Each frame has PRE, PNR, and POST frame numbers. The temporal window for an action spans from the PRE Frame to its POST Frame.

Review the **provided scene graphs** carefully and provide:
1. Up to 5 possible answers, each containing:
   - start_frame (integer): where the relevant action begins
   - end_frame (integer): where the relevant action ends
   - reasoning (string): your explanation for why you chose these frames **based SOLELY on the provided graphs. If you believe the answer is not in these graphs, clearly state this in your reasoning for your best estimation.

YOUR RESPONSE MUST BE A JSON ARRAY OF OBJECTS:
[
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  {
    "start_frame": integer,
    "end_frame": integer,
    "reasoning": "your step-by-step reasoning for this prediction"
  },
  ...
]

Include at least 1 prediction and at most 5 predictions, ordered from most likely to least likely.
"""

# Create the OpenAI client
openai = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY", "YOUR_API_KEY_HERE"),
    base_url="https://api.deepseek.com",
    timeout=120  # Increased timeout to allow for longer processing
)

# Using as embedding model 
embedding_model_name = 'all-MiniLM-L6-v2'
embedding_model = SentenceTransformer(embedding_model_name)

EMBED_FNS = {
    "triplet": get_triplets,
    "incident": get_incidents,
    "obj_names": get_name_objects,
    "verb_objs": get_verb_object_pairs,
}
ENCODER_FNS = {"triplet": triplet_encoder, "incident": incident_encoder}
PREDS_PATH = ""
GRAPHS_MEMORY_PATH = ""
BENCHMARK_PATH = ""


def print_prompt_to_txt(prompt):
    with open("prompt.txt", "w") as prompt_file:
        prompt_file.write(prompt)

# --- Core RAG Functions ---

def get_text_embeddings(texts):
    """
    Generates embeddings for a list of texts.
    Args:
        texts (list of str): The texts to embed.
    Returns:
        numpy.ndarray: A 2D array where each row is an embedding.
    """
    logging.info(f"Generating embeddings for {len(texts)} texts using {embedding_model_name}...")
    embeddings = embedding_model.encode(texts, convert_to_tensor=False)
    # convert_to_tensor=False returns numpy arrays, which is fine for scikit-learn
    logging.info("Embeddings generated.")
    return embeddings

def retrieve_relevant_info(query, graphs_txt, graphs_embeddings, top_k=3):
    """
    Retrieves the top_k most relevant documents for a given query.
    Args:
        query (str): The user's query.
        graphs_txt (list of str): The list of original graphs.
        graphs_embeddings (numpy.ndarray): Pre-computed embeddings for the documents.
        top_k (int): The number of most relevant documents to return.
    Returns:
        list of str: The top_k most relevant document texts.
    """
    logging.info(f"Retrieving top {top_k} relevant documents for query: '{query}'")
    query_embedding = embedding_model.encode([query], convert_to_tensor=False)

    # Calculate cosine similarity between the query embedding and all document embeddings
    similarities = cosine_similarity(query_embedding, graphs_embeddings)[0]
    # [0] because cosine_similarity returns a 2D array, even for a single query

    # Get the indices of the top_k most similar documents
    # argsort sorts in ascending order, so we take the last 'top_k' elements after sorting
    # and then reverse them to get descending order.
    top_k_indices = np.argsort(similarities)[-top_k:][::-1]

    #relevant_graphs = [graphs_txt[i] for i in top_k_indices]
    logging.info(f"Retrieved {len(top_k_indices)} documents.")
    return top_k_indices 
# ------------ 

def generate_prompt(graph_encoder, video_uid):
    prompt = "Context:\n"
    prompt += INTRO_TRIPLET_PROMPT if graph_encoder == "triplet" else INTRO_INCIDENT_PROMPT
    prompt += "\n\nAvailable action scene graphs:\n"
    with open(GRAPHS_MEMORY_PATH, "r") as csvfile:
        csv_reader = csv.DictReader(csvfile)
        index = 0
        for row in csv_reader:
            if row["graph_txt"] == "" or row["video_uid"] != video_uid:
                continue
            prompt += ENCODER_FNS[graph_encoder](
                row["graph_txt"], row["pre"], row["pnr"], row["post"]
            )
            prompt += "\n"
            index += 1

    return prompt

# Use RAG to give the model a relevant context
def generate_prompt_with_relevant_graphs(graph_encoder, video_uid, query, embedding, win_size):
    prompt = "Context:\n"
    prompt += INTRO_TRIPLET_PROMPT_RAG if graph_encoder == "triplet" else INTRO_INCIDENT_PROMPT_RAG
    prompt += "\n\nRelevant action scene graphs (these are pre-selected based on the query and may not cover the entire video):\n"
    with open(GRAPHS_MEMORY_PATH, "r") as csvfile:
        csv_reader = csv.DictReader(csvfile)
        index = 0
        all_graphs_txt = [] # contains all graphs as a text for embedding
        all_graphs_values = {} # contains all associated value to each graph
        for row in csv_reader:
            if row["graph_txt"] == "" or row["video_uid"] != video_uid:
                continue
            else:
                graph_values = [index, row["pre"], row["pnr"], row["post"]]
                all_graphs_values.setdefault(row["graph_txt"], graph_values)
                all_graphs_txt.append(row["graph_txt"])
                index += 1

        if embedding != "simple":
            graphs_to_embed = EMBED_FNS[embedding](all_graphs_txt) 
        else:
            graphs_to_embed = all_graphs_txt

        # 1. Get embeddings for all graphs 
        graph_embeddings = get_text_embeddings(graphs_to_embed)

        # 2. Retrieve relevant graphs 
        relevant_graphs_indices = retrieve_relevant_info(query, all_graphs_txt, graph_embeddings, top_k=5)
        final_graphs_indices = set()

        # get temporal adjacent graphs (num = win_size)
        for semantic_idx in relevant_graphs_indices:
            final_graphs_indices.add(semantic_idx)
            if win_size > 1:
                num_neighbors_each_side = (win_size - 1) // 2
                for i in range(1, num_neighbors_each_side + 1):
                    if semantic_idx - i >= 0:
                        final_graphs_indices.add(semantic_idx - i)
                    if semantic_idx + i < len(all_graphs_txt):
                        final_graphs_indices.add(semantic_idx + i)

        relevant_graphs = [all_graphs_txt[i] for i in final_graphs_indices]
        relevant_graphs_values = {graph: all_graphs_values[graph] for graph in relevant_graphs}
        relevant_graph_values_sorted = sorted(relevant_graphs_values, key=lambda x: relevant_graphs_values[x][1])

        logging.info(f"\n--- Relevant Context Found (Window: {win_size})---")
        for i, doc in enumerate(relevant_graphs):
            logging.info(f"Context {i+1}: {doc[:100]}...") # Print first 100 chars


        for graph in relevant_graph_values_sorted:
            graph_values = all_graphs_values[graph]
            prompt += ENCODER_FNS[graph_encoder](graph, graph_values[1], graph_values[2], graph_values[3])
            prompt += "\n\n"

    return prompt


def extract_guesses_from_text(text):
    """
    Parse the text response to extract multiple guesses
    """
    # Try to extract JSON array from the response
    json_match = re.search(r'```json\s*(\[.*?\])\s*```', text, re.DOTALL)
    if json_match:
        logging.info("Regex matched json string")
        try:
            data = json.loads(json_match.group(1))
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            logging.warning("Failed parsing json with regex matching")
            pass
    
    # Try to parse regular JSON array
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and 'start_frame' in data and 'end_frame' in data:
            # If it's a single object, convert to a list with one item
            return [data]
    except json.JSONDecodeError:
        logging.warning("Failed to parse json with regular array")
        pass
    
    # If we can't extract a list, try to extract a single prediction and convert to list
    single_guess = extract_single_guess_from_text(text)
    if single_guess:
        return [single_guess]
    
    # If all else fails, return None
    return None

def extract_single_guess_from_text(text):
    """
    Extract a single guess from text when JSON parsing fails
    """
    # Try to extract frame numbers using regex
    start_frame_match = re.search(r'start_frame["\s:]+(\d+)', text, re.IGNORECASE)
    end_frame_match = re.search(r'end_frame["\s:]+(\d+)', text, re.IGNORECASE)
    
    if start_frame_match and end_frame_match:
        return {
            "start_frame": int(start_frame_match.group(1)),
            "end_frame": int(end_frame_match.group(1)),
            "reasoning": "Extracted from text response"
        }
    
    # Look for patterns like "Start frame: 12345"
    start_match = re.search(r'start frame[:\s]+(\d+)', text, re.IGNORECASE)
    end_match = re.search(r'end frame[:\s]+(\d+)', text, re.IGNORECASE)
    
    if start_match and end_match:
        return {
            "start_frame": int(start_match.group(1)),
            "end_frame": int(end_match.group(1)),
            "reasoning": "Extracted from text response"
        }
    
    return None

# get predictions in the format required for eval
def get_nlq_predictions(encoder, prev_predictions=[], rag=False, embedding="simple", win_size=1):
    predictions = []

    with open(BENCHMARK_PATH, "r") as benchmark_file:
        benchmark_json = json.load(benchmark_file)

    for item in benchmark_json:
        if "nlq_annotations" not in benchmark_json[item]:
            continue
        video_uid = benchmark_json[item]["video_uid"]
        for annotation in benchmark_json[item]["nlq_annotations"]:
            annotation_uid = annotation["annotation_uid"]
            for index in range(len(annotation["language_queries"])):

                # check if the query was already took in consideration
                if prev_predictions:
                    skip_pred = False
                    for prediction in prev_predictions:
                        prev_vuid = prediction["video_uid"]
                        prev_auid = prediction["annotation_uid"]
                        prev_idx = prediction["query_idx"]
                        if (video_uid, annotation_uid, index) == (prev_vuid, prev_auid, prev_idx):
                            skip_pred = True
                            break
                    if skip_pred:
                        logging.info(f"Skipping query (already present): video {video_uid} - index {index}")
                        continue

                query = annotation["language_queries"][index]["query"]
                if ("overlap_ts" not in annotation["language_queries"][index]
                    or annotation["language_queries"][index]["query_label"].find("did") == -1
                ):
                    continue
                
                #prompt = generate_prompt(encoder, video_uid)
                if rag:
                    prompt = generate_prompt_with_relevant_graphs(
                        encoder, video_uid, query, embedding, win_size
                    )
                else:
                    prompt = generate_prompt(encoder, video_uid)

                print_prompt_to_txt(prompt)
                
                try:
                    logging.info(f"Sending query: {query}")
                    
                    # Use the standard OpenAI client directly
                    completion = openai.chat.completions.create(
                        model="deepseek-reasoner",
                        messages=[
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": query}
                        ],
                        stream=False
                    )
                    
                    content = completion.choices[0].message.content
                    # Uncomment for debugging
                    logging.info(f"Raw response: {content}")
                    
                    # Parse the response to get multiple guesses
                    guesses = extract_guesses_from_text(content)
                    
                    if guesses:
                        logging.info(f"Parsed {len(guesses)} guesses")
                        # Convert guesses to the required prediction format
                        predicted_times = []
                        for i, guess in enumerate(guesses):
                            predicted_times.append([guess["start_frame"], guess["end_frame"]])
                            # Print condensed version of each guess
                            logging.info(f"Guess {i+1}: Start={guess['start_frame']}, End={guess['end_frame']}")
                        
                        new_datum = {
                            "video_uid": video_uid,
                            "annotation_uid": annotation_uid,
                            "query_idx": index,
                            "predicted_times": predicted_times,
                        }
                        logging.info(f"Prediction: {new_datum}")
                        predictions.append(new_datum)
                    else:
                        logging.info("Failed to parse response")
                
                except Exception as e:
                    logging.info(f"Error processing query: {e}")
                    continue

    return predictions

def main():
    parser = argparse.ArgumentParser(
        description="Prompt an LLM for episodic memory retrieval task"
    )

    parser.add_argument(
        "-e", "--encoder", help="Type of graph encoder to use", required=True
    )
    parser.add_argument(
        "-b",
        "--benchmark",
        help="Path to benchmark file to build the prompt",
        required=True,
    )
    parser.add_argument(
        "-g",
        "--graphs",
        help="Path to graph memory file to build the prompt",
        required=True,
    )
    parser.add_argument(
        "-p",
        "--predictions",
        help="Path to json file to store predictions",
        required=True,
    )
    parser.add_argument(
        "-r",
        "--rag",
        action="store_true",
        help="Use RAG to retrieve the most appropriate graphs for the context"
    )
    parser.add_argument(
        "--embedding",
        choices=["simple","triplet","incident","obj_names","verb_objs"],
        default="simple",
        help="Embedding chosen for graphs (default: simple)"
    )
    parser.add_argument(
        "--window",
        type=int,
        choices=[1,3],
        default=1,
        help="Number of temporal adjacent graphs to retrieve for RAG" 
    )

    args = parser.parse_args()

    global BENCHMARK_PATH
    global GRAPHS_MEMORY_PATH
    global PREDS_PATH
    BENCHMARK_PATH = args.benchmark
    GRAPHS_MEMORY_PATH = args.graphs
    PREDS_PATH = args.predictions

    logging.info(f"Benchmark Path: {BENCHMARK_PATH}")
    logging.info(f"Graphs Annotated Path: {GRAPHS_MEMORY_PATH}")

    prev_predictions = []
    if os.path.exists(PREDS_PATH):
        with open(PREDS_PATH, "r") as f:
            prev_predictions = json.load(f)
            if prev_predictions:
                logging.info("Found previous predictions")
    
    if args.rag:
        logging.info(f"Using RAG for prompt - Embedding chosen: {args.embedding}")
        predictions = get_nlq_predictions(args.encoder, prev_predictions=prev_predictions, rag=True, embedding=args.embedding, win_size=args.window)
    else:
        predictions = get_nlq_predictions(args.encoder)
    logging.info(f"Total predictions: {len(predictions)}")

    if prev_predictions:
        predictions.extend(prev_predictions)

    # Write all predictions to file at once
    with open(PREDS_PATH, "w") as file_id:
        json.dump(predictions, file_id, indent=4)
    logging.info(f"Wrote {len(predictions)} predictions to {PREDS_PATH}")

if __name__ == "__main__":
    main()
