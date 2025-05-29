import os
import re
import logging
import csv
import openai  # Your existing import, ensure it's configured for DeepSeek/Gemini
import argparse
import json
from typing import Optional, Dict, Any, List
from collections import defaultdict
import sys
import time  # For potential delays

# Assuming graph_encoders.py is in the same directory or accessible
from graph_encoders import graph_txt_to_nx, incident_encoder

# Configure basic logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

global PROMPT_VIDEO_SEGMENT
PROMPT_VIDEO_SEGMENT = """
CONTEXT:
You are an AI assistant generating high-quality, natural-sounding, and diverse training data for a Natural Language Query (NLQ) model performing egocentric video analysis. Your goal is to create unique and informative questions based on a SEQUENCE of action scene graphs from a single first-person video segment.

INPUT:
You will be provided with a LIST of chronologically ordered action scene graphs, all belonging to the SAME video segment. Each graph G(i) in the sequence is identified by a "graph_id" and describes an action including:
- Nodes: CW, action verb, direct object, tools/body parts ('with'/'in'), locations ('on'/'in'/'from'/'under').
- Connections: Relationships between nodes.
- Temporal Window: Each G(i) has PRE (start) and POST (end) frame numbers.

YOUR TASK:
Based on the ENTIRE SEQUENCE of provided action scene graphs for this video segment:
1.  Identify distinct and interesting events or pieces of information that a person might query about this video segment.
2.  For each of these, formulate ONE natural language question from the perspective of the camera wearer ("I").
3.  CRUCIAL: Each generated question MUST be answerable by finding a specific temporal window (or a sequence of a few related temporal windows) within the provided graphs.
4.  AIM FOR DIVERSITY: Generate varied questions focusing on different objects, actions, or locations. Avoid very similar questions.
5.  NATURALNESS & SYNONYMS:
    *   Frame questions naturally.
    *   You are ENCOURAGED to use close synonyms for verbs and objects if it improves naturalness, BUT the synonym MUST retain the core meaning from the graph(s).

    **FEASIBLE QUESTION TEMPLATES (You should follow one of these templates. Please avoid yes/no questions like "Did I [do something]?"):**
    *   "What [Object] did I [Action Verb]?"
    *   "Where did I [Action Verb] the [Object]?"
    *   "What did I put in the [Location]?"
    *   "Where did I put the [Object]?"
    *   "Where was [Object X] before I [Action Y involving X or another event]?" (Only if "event Y" is also in the provided graph sequence)
    *   "What did I do after I [Action Y]?" (Only if actions following Y are in the provided graph sequence)
    *   "In what location did I use/see the [Object X]?" (If an action implies using/seeing at a specific location within the graphs)

6.  STRICTLY AVOID questions that:
    *   Cannot be answered SOLELY from the information within the provided sequence of graphs.
    *   Ask "How many...?"
    *   Require complex state inference not directly supported by action verbs in the graphs.
    *   Refer to other people.
    *   Too generic questions, like "What did I [action]?"
7.  For each question, determine the most relevant PRE_FRAME (start_frame) and POST_FRAME (end_frame) from the graph(s) that primarily answer your question. This might be from one graph or span the start of one and end of another if the query links them.

OUTPUT FORMAT:
Provide your response as a SINGLE JSON ARRAY of question objects. Each object should have "question", "start_frame", and "end_frame". If you cannot form at least one good, answerable, and reasonably unique question for the entire segment, return an empty array `[]`.
[
  {
    "question": "Generated question 1.",
    "start_frame": PRE_FRAME_OF_RELEVANT_STARTING_GRAPH,
    "end_frame": POST_FRAME_OF_RELEVANT_ENDING_GRAPH
  }
  // ... up to 5 objects
]

EXAMPLE INPUT (Illustrative sequence of graphs from one video_uid, formatted by incident_encoder):
[
  {
    "graph_id": "vid1_g0", // Adjusted index to match typical encoder output
    "graph_description": "G(0):\\nG describes a graph among CW, pick, drill, table, left hand.\\nIn this graph:\\nCW is connected to pick (action).\\npick is connected to drill (dobj), table (from), left hand (with).\\ndrill is connected to pick (acted_upon).\\ntable is connected to pick (location_of_action).\\nleft hand is connected to pick (instrument).\\n(PRE frame=1005, PNR frame=1021, POST frame=1060)"
  },
  {
    "graph_id": "vid1_g1",
    "graph_description": "G(1):\\nG describes a graph among CW, drill, wood, driller, left hand.\\nIn this graph:\\nCW is connected to drill (action).\\ndrill is connected to wood (dobj), driller (with), left hand (with).\\nwood is connected to drill (acted_upon).\\ndriller is connected to drill (instrument).\\nleft hand is connected to drill (instrument).\\n(PRE frame=1798, PNR frame=1843, POST frame=1904)"
  },
  {
    "graph_id": "vid1_g2",
    "graph_description": "G(2):\\nG describes a graph among CW, place, drill, workbench, left hand.\\nIn this graph:\\nCW is connected to place (action).\\nplace is connected to drill (dobj), workbench (on), left hand (with).\\ndrill is connected to place (acted_upon).\\nworkbench is connected to place (location_of_action).\\nleft hand is connected to place (instrument).\\n(PRE frame=3122, PNR frame=3135, POST frame=3146)"
  }
]

EXAMPLE OUTPUT JSON (for the illustrative input above):
[
  {
    "question": "Where did I get the power tool from before using it on the wood?",
    "start_frame": 1005,
    "end_frame": 1060
  },
  {
    "question": "What did I do with the drill after picking it from the table?",
    "start_frame": 1798,
    "end_frame": 1904
  },
  {
    "question": "Where did I finally set down the drill?",
    "start_frame": 3122,
    "end_frame": 3146
  }
]
"""

# Use environment variable for API key
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    logging.error("GEMINI_API_KEY environment variable not set.")
    # You might want to exit here or use a placeholder that will clearly fail
    API_KEY = "YOUR_API_KEY_HERE"  # Placeholder

client = openai.OpenAI(
    api_key=API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",  # Standard GEMINI URL
    timeout=180,  # Increased timeout for potentially larger batch processing
)


def append_to_json_list_file(filename, new_objects: List[Dict]):
    if not new_objects:  # Don't do anything if the list of new objects is empty
        return

    if not os.path.exists(filename) or os.path.getsize(filename) == 0:
        data = []
    else:
        try:
            with open(filename, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                logging.warning(
                    f"File {filename} did not contain a list. Reinitializing."
                )
                data = []
        except json.JSONDecodeError:
            logging.warning(f"File {filename} was not valid JSON. Reinitializing.")
            data = []
        except Exception as e:
            logging.error(f"Error reading {filename}: {e}. Reinitializing.")
            data = []

    # Add new objects, potentially checking for duplicates if needed
    # For simplicity here, we're just appending.
    # A more robust duplicate check might involve video_uid + question + frames.
    for new_obj in new_objects:
        if new_obj not in data:  # Simple whole object duplicate check
            data.append(new_obj)
        else:
            logging.info(
                f"Object already exists, skipping: {new_obj.get('question', 'N/A')[:50]}"
            )

    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        logging.error(f"Error writing to {filename}: {e}")


def parse_llm_response_array(response_text: str) -> List[Dict[str, Any]]:
    """
    Parses the LLM's response, expecting a JSON array of question objects.
    """
    try:
        # Try to find the outermost array brackets
        start_array = response_text.find("[")
        end_array = response_text.rfind("]")
        if start_array != -1 and end_array != -1 and end_array > start_array:
            json_array_str = response_text[start_array : end_array + 1]
        else:
            # If no clear array, maybe it's a single object or malformed
            # Try to see if it's a single JSON object
            if response_text.strip().startswith("{") and response_text.strip().endswith(
                "}"
            ):
                json_array_str = f"[{response_text.strip()}]"  # Wrap it in an array
            else:
                logging.warning(
                    "LLM response does not appear to be a JSON array or a single JSON object."
                )
                return []

        parsed_array = json.loads(json_array_str)
        if not isinstance(parsed_array, list):
            logging.error(
                f"LLM response parsed but is not a list: {type(parsed_array)}"
            )
            return []

        valid_questions = []
        for item in parsed_array:
            if not isinstance(item, dict):
                logging.warning(
                    f"Skipping non-dictionary item in LLM response array: {item}"
                )
                continue

            question = item.get("question")
            start_frame_raw = item.get("start_frame")
            end_frame_raw = item.get("end_frame")

            # Validate question (can be null or empty string, which we'll treat as None)
            if question is not None and not isinstance(question, str):
                logging.warning(
                    f"Invalid type for 'question': {type(question)}. Treating as no question."
                )
                question = None
            elif isinstance(question, str) and not question.strip():
                question = None  # Standardize empty to None

            # Validate frames
            start_frame, end_frame = None, None
            valid_frames = True
            try:
                if start_frame_raw is not None:
                    start_frame = int(start_frame_raw)
                if end_frame_raw is not None:
                    end_frame = int(end_frame_raw)

                if start_frame is None or end_frame is None:
                    logging.warning(f"Missing start or end frame in item: {item}")
                    valid_frames = False
                elif start_frame > end_frame:
                    logging.warning(
                        f"Invalid frame order in item: start={start_frame}, end={end_frame}. Item: {item}"
                    )
                    valid_frames = False
            except (ValueError, TypeError):
                logging.warning(f"Non-integer frame numbers in item: {item}")
                valid_frames = False

            if valid_frames:
                # Only add if either there's a question, or if even without a question, frames are valid (as per prompt)
                # However, for practical purposes, we usually want a question.
                # Let's decide to only add if question is not None for this specific implementation.
                if question is not None:
                    valid_questions.append(
                        {
                            "question": question,
                            "start_frame": start_frame,
                            "end_frame": end_frame,
                        }
                    )
                elif question is None and (
                    start_frame is not None and end_frame is not None
                ):
                    logging.info(
                        f"LLM returned null question but valid frames for an item: {item}. Not adding to results unless logic changes."
                    )
            else:
                logging.warning(f"Skipping item due to invalid frames: {item}")

        return valid_questions

    except json.JSONDecodeError as e:
        logging.error(
            f"Failed to decode LLM response as JSON array: {e}. Response: '{response_text[:200]}...'"
        )
        return []
    except Exception as e:
        logging.error(
            f"Unexpected error parsing LLM response array: {e}. Response: '{response_text[:200]}...'"
        )
        return []


def format_graph_for_prompt(graph_row, graph_idx_in_video, video_uid):
    """Formats a single graph row into the dictionary structure for the prompt's list."""
    g_txt = graph_row["graph_txt"]
    G = graph_txt_to_nx(g_txt)

    # Reconstruct the G(i) style text for graph_description
    # This assumes graph_txt is already in the "CW - verb - ..." format
    # You might not need graph_txt_to_nx or incident_encoder if graph_txt is sufficient
    graph_description_str = (
        f"{incident_encoder(G,graph_idx_in_video,graph_row['pre'],graph_row['pnr'],graph_row['post'])}"
    )

    return {
        "graph_id": f"{video_uid}_g{graph_idx_in_video}",
        "graph_description": graph_description_str.replace('"', '\\"').replace(
            "\n", "\\n"
        ),
    }


def create_nlq_questions_for_video_segment(
    video_uid_identifier: str,  # This will be video_uid or video_uid_chunkX
    graph_rows_for_segment: List[Dict],
    output_json_filename: str,
    processed_log_filename: str,
):
    if os.path.exists(processed_log_filename):
        with open(processed_log_filename, "r", encoding="utf-8") as f_log:
            processed_segments = {line.strip() for line in f_log}
        if video_uid_identifier in processed_segments:
            logging.info(f"Segment {video_uid_identifier} already processed. Skipping.")
            return

    input_graphs_list_for_prompt = []
    for idx, graph_row in enumerate(graph_rows_for_segment):
        input_graphs_list_for_prompt.append(
            format_graph_for_prompt(
                graph_row, idx, video_uid_identifier
            )  # Use original video_uid for graph_id if desired
        )

    if not input_graphs_list_for_prompt:
        logging.warning(f"No graphs to process for segment {video_uid_identifier}")
        return

    input_graphs_list_str = json.dumps(input_graphs_list_for_prompt, indent=2)

    current_prompt = PROMPT_VIDEO_SEGMENT  # Use the new batch-oriented prompt
    current_prompt += f"\n--- START OF INPUT GRAPHS LIST (for video segment {video_uid_identifier}) ---\n"
    current_prompt += input_graphs_list_str
    current_prompt += "\n--- END OF INPUT GRAPHS LIST ---\n"
    current_prompt += (
        "\nGenerate the JSON array output based on the list of graphs provided above.\n"
    )

    #logging.info(f"Prompt created:\n {current_prompt}")
    logging.info(
        f"Processing segment {video_uid_identifier} with {len(graph_rows_for_segment)} graphs."
    )

    try:
        completion = client.chat.completions.create(
            model="gemini-2.5-flash-preview-04-17",
            reasoning_effort="high",
            messages=[
                {"role": "user", "content": current_prompt},
            ],
            #max_tokens=2048,
            temperature=0.2,  # Low for adherence, but allow some synonym flexibility
        )
        content = completion.choices[0].message.content
        logging.debug(f"Raw LLM response for {video_uid_identifier}:\n {content}")

        content = None # Initialize content to None
        if completion and completion.choices:
            if len(completion.choices) > 0:
                choice = completion.choices[0]
                if choice and choice.message:
                    content = choice.message.content
                    logging.debug(f"Raw LLM response for {video_uid_identifier}:\n {content}")
                else:
                    logging.error(f"API response for {video_uid_identifier} missing 'message' or 'choice.message' is None. Choice: {choice}")
            else:
                logging.error(f"API response for {video_uid_identifier} has empty 'choices' list. Completion: {completion}")
        else:
            logging.error(f"API response for {video_uid_identifier} is None or has no 'choices'. Completion: {completion}")

        if content is None:
            logging.error(f"Could not extract content for {video_uid_identifier}. Skipping further processing for this segment.")
            # Log as processed to avoid retrying a consistently failing segment, or handle retry logic
            with open(processed_log_filename, "a", encoding="utf-8") as f_log:
                f_log.write(f"{video_uid_identifier} (API content error)\n")
            # Add to failed segments for investigation
            with open("failed_segments_api_content.txt", "a", encoding="utf-8") as f_err:
                f_err.write(f"{video_uid_identifier}\n")
            return # Exit this function call for the current segment
        generated_question_objects = parse_llm_response_array(content)

        if generated_question_objects:
            final_objects_to_save = []
            for q_obj in generated_question_objects:
                # Add back the video_uid and other metadata
                if "question" not in q_obj or "start_frame" not in q_obj or "end_frame" not in q_obj:
                    logging.info("Obj is missing one key - skipped")        
                    continue
                final_objects_to_save.append(
                    {
                        "video_uid": video_uid_identifier,  # original video_uid
                        "query": q_obj[
                            "question"
                        ],  # Renamed from "question" to "query" for consistency
                        "start_frame": q_obj["start_frame"],
                        "end_frame": q_obj["end_frame"],
                        # "source_segment_identifier": video_uid_identifier # Optional: to trace back to chunk
                    }
                )
            append_to_json_list_file(output_json_filename, final_objects_to_save)
            logging.info(
                f"Saved {len(final_objects_to_save)} questions for segment {video_uid_identifier}"
            )
        else:
            logging.info(
                f"LLM generated no suitable/parsable questions for segment {video_uid_identifier}."
            )

        # Log as processed even if no questions were saved, to avoid retrying
        with open(processed_log_filename, "a", encoding="utf-8") as f_log:
            f_log.write(f"{video_uid_identifier}\n")

    except openai.APIError as e:
        logging.error(f"API Error for segment {video_uid_identifier}: {e}")
    except Exception as e:
        logging.error(f"Generic error processing segment {video_uid_identifier}: {e}")
        # Optionally, log this segment to a separate error file for retry
        with open("failed_segments.txt", "a", encoding="utf-8") as f_err:
            f_err.write(f"{video_uid_identifier}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate NLQ questions from video action graphs using LLM (batch by video segment)."
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="Path to the input CSV graphs_extended.csv",
    )
    parser.add_argument(
        "--output_json_path",
        type=str,
        required=True,
        help="Path to write the augmented_data.json",
    )
    parser.add_argument(
        "--processed_log_path",
        type=str,
        default="processed_video_segments.txt",
        help="Path to a log file for tracking processed video segments/chunks to allow resuming.",
    )
    parser.add_argument(
        "--api_call_delay_seconds",
        type=float,
        default=1.0,
        help="Delay in seconds between API calls to respect rate limits.",
    )

    args = parser.parse_args()

    if not os.path.isfile(args.csv_path):
        print(f"Error: CSV file not found at {args.csv_path}", file=sys.stderr)
        sys.exit(1)

    video_graphs_map = defaultdict(list)
    logging.info(f"Reading graphs from {args.csv_path}...")
    with open(args.csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for i, row_content in enumerate(reader):
            if not all(
                key in row_content
                for key in ["video_uid", "pre", "pnr", "post", "graph_txt"]
            ):
                logging.warning(
                    f"Skipping CSV row {i+1} due to missing essential columns."
                )
                continue
            try:
                # Validate and convert frame numbers early
                row_content["pre"] = int(row_content["pre"])
                row_content["pnr"] = int(row_content["pnr"])
                row_content["post"] = int(row_content["post"])
                video_graphs_map[row_content["video_uid"]].append(row_content)
            except ValueError:
                logging.warning(
                    f"Skipping CSV row {i+1} due to non-integer frame numbers."
                )
                continue
    logging.info(
        f"Finished reading graphs. Found {len(video_graphs_map)} unique video_uids."
    )

    total_videos = len(video_graphs_map)
    processed_video_count = 0
    for video_uid, all_graph_rows_for_this_video in video_graphs_map.items():
        processed_video_count += 1
        logging.info(
            f"--- Processing video {video_uid} ({processed_video_count}/{total_videos}) ---"
        )

        num_graphs_in_video = len(all_graph_rows_for_this_video)

        logging.info(
            f"total number of graphs: {num_graphs_in_video}"
        )

        create_nlq_questions_for_video_segment(
            video_uid,
            all_graph_rows_for_this_video,
            args.output_json_path,
            args.processed_log_path,
        )
        if args.api_call_delay_seconds > 0:
            logging.info(
                f"Waiting for {args.api_call_delay_seconds}s before next API call..."
            )
            time.sleep(args.api_call_delay_seconds)

    logging.info("Finished processing all videos.")
