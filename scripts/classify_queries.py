import argparse
import json
import torch
from transformers import pipeline

def get_queries_to_classify(benchmark):
    queries = []
    for item in benchmark:
        if "nlq_annotations" in benchmark[item]:
            video_uid = benchmark[item]["video_uid"]
            for annotation in benchmark[item]["nlq_annotations"]:
                annotation_uid = annotation["annotation_uid"]
                for query_item in annotation["language_queries"]:
                    if "overlap_ts" in query_item:
                        queries.append((query_item["query"], video_uid, annotation_uid))
    return queries

def classify_queries(queries, candidate_labels=None):
    """
    Perform zero-shot classification on first-person video queries to determine if they're about:
    1. The environment/objects (not about camera wearer's actions)
    2. Actions performed by the camera wearer
    
    Args:
        queries (list): List of query strings to classify
        candidate_labels (list, optional): Custom labels for classification.
            Defaults to ['object or environment related', 'camera wearer action']
    
    Returns:
        list: Classification results with scores
    """
    if candidate_labels is None:
        candidate_labels = ['question about what I observed', 'question about what I did']
    
    # Initialize zero-shot classification pipeline
    classifier = pipeline("zero-shot-classification", 
                         model="facebook/bart-large-mnli")
    
    results = []
    for query in queries:
        # Get classification result
        result = classifier(query[0], candidate_labels)
        
        # Determine the most likely category
        top_category = result['labels'][0]
        top_score = result['scores'][0]
        
        # Create a more readable result structure
        classification = {
            'query': query[0],
            'classification': 'Type 1 (what I observed)' if top_category == candidate_labels[0] else 'Type 2 (what I did)',
            'confidence': top_score,
            'detailed_scores': dict(zip(result['labels'], result['scores'])),
            'video_uid': query[1],
            'annotation_uid': query[2]
        }
        
        results.append(classification)
    
    return results

def main():
    parser = argparse.ArgumentParser(
                    prog='Classify NLQ queries',
                    description='What the program does'
    ) 

    parser.add_argument('path_to_benchmark')
    parser.add_argument('path_to_classification')
    args = parser.parse_args()

    with open(f"{args.path_to_benchmark}/benchmark.json", "r") as benchmark_file:
        benchmark = json.load(benchmark_file)
    
    queries = get_queries_to_classify(benchmark)
    # Option 1: Default labels
    results = classify_queries(queries)
    
    # Option 2: Custom, more specific labels
    custom_labels = [
        'information about things I saw or observed in my surroundings',
        'information about activities or tasks I personally performed'
    ]
    custom_results = classify_queries(queries, custom_labels)
    
    with open(f"{args.path_to_classification}/queries_classification.json", "w") as queries_classification_file:
        json.dump(results, queries_classification_file, indent=4)
    print("output written into " + args.path_to_classification + "/queries_classification.json")
    
    # Analyze performance
    print("\n===== Analysis =====")
    type1_queries = [q for q, r in zip(queries, results) 
                   if r['classification'] == 'Type 1 (what I observed)']
    type2_queries = [q for q, r in zip(queries, results) 
                   if r['classification'] == 'Type 2 (what I did)']
    
    print(f"Type 1 (what I observed) queries: {len(type1_queries)}")
    print(f"Type 2 (what I did) queries: {len(type2_queries)}")

# Example usage
if __name__ == "__main__":
    main()
