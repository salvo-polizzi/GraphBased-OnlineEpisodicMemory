import argparse
import json
import torch
from transformers import pipeline

EGO4D_PATH = "../ego4d_data/v2/annotations"
EASG_PATH = "../EASG"


def filter_video_uids_duplicates(video_uids, data_name):
    init_len = len(video_uids)
    print("total " + data_name + ": " + str(init_len))
    count_uids = {}
    for uid in video_uids:
        if uid in count_uids:
            count_uids[uid] += 1
        else:
            count_uids[uid] = 1

    duplicate_uids = [uid for uid in count_uids if count_uids[uid] > 1]

    for uid in duplicate_uids:
        while count_uids[uid] > 1:
            video_uids.remove(uid)
            count_uids[uid] -= 1
    if init_len > len(video_uids):
        print("filtered " + data_name + ": " + str(len(video_uids)))

def get_range_ts_easg(video_uids, easg_data):
    easg_range = {}
    for uid in video_uids:
        for item in easg_data:
            if easg_data[item]["video_uid"] == uid:
                min_ts = easg_data[item]["graphs"][0]["pre"]
                max_ts = easg_data[item]["graphs"][-1]["post"]
                easg_range[uid] = {
                    "min_ts": min_ts,
                    "max_ts": max_ts
                }
                break
    return easg_range

def get_num_queries_from_overlap_uids(
    videos,
    overlap_video_uids,
    easg_data,
    data_name,
    is_nlq=False,
    show_num_queries_per_video=False,
):
    num_queries = 0
    num_queries_ts = 0
    easg_video_ts = get_range_ts_easg(overlap_video_uids, easg_data)
    for video_uid in overlap_video_uids:
        for video in videos:
            if video["video_uid"] == video_uid:
                num_queries_video = 0
                for clip in video["clips"]:
                    for annotation in clip["annotations"]:
                        if not is_nlq:
                            num_queries += len(annotation["labels"])
                            num_queries_video += len(annotation["labels"])
                            for label in annotation["labels"]:
                                min_ts = easg_video_ts[video_uid]["min_ts"]
                                max_ts = easg_video_ts[video_uid]["max_ts"]
                                start_frame = label["video_start_frame"]
                                end_frame = label["video_end_frame"]
                                if min_ts <= start_frame <= max_ts and min_ts <= end_frame <= max_ts:
                                    num_queries_ts += 1
                        else:
                            num_queries += len(annotation["language_queries"])
                            num_queries_video += len(annotation["language_queries"])
                            for query_item in annotation["language_queries"]:
                                min_ts = easg_video_ts[video_uid]["min_ts"]
                                max_ts = easg_video_ts[video_uid]["max_ts"]
                                start_frame = query_item["video_start_frame"]
                                end_frame = query_item["video_end_frame"]
                                if min_ts <= start_frame <= max_ts and min_ts <= end_frame <= max_ts:
                                    num_queries_ts += 1
                if show_num_queries_per_video:
                    print(
                        "uid: " + str(video_uid) + ", queries: " + str(num_query_video)
                    )
                break
    print("overlap queries (video) " + data_name + ": " + str(num_queries))
    print("overlap queries (timestamps) " + data_name + ": " + str(num_queries_ts))


def get_overlap_video_uids(queries_uids, easg_uids, print_list=False):
    num_overlap = 0
    list_overlap = []
    for query_video_uid in queries_uids:
        for easg_video_uid in easg_uids:
            if query_video_uid == easg_video_uid:
                num_overlap += 1
                list_overlap.append(query_video_uid)
                break
    print("total videos overlap: " + str(num_overlap))
    if print_list:
        print("list: " + str(list_overlap))
    return list_overlap


def create_json_benchmark(video_uids_overlap, easg_graphs, mq_videos, nlq_videos):
    benchmark = {}
    easg_video_ts = get_range_ts_easg(video_uids_overlap, easg_graphs)    
    for uid in video_uids_overlap:
        item_to_annotate = ""
        for item in easg_graphs:
            if easg_graphs[item]["video_uid"] == uid:
                item_to_annotate = item
                benchmark[item] = easg_graphs[item]
                break
        for video in mq_videos:
            mq_annotations = []
            if video["video_uid"] == uid:
                for clip in video["clips"]:
                    mq_annotations += clip["annotations"]
                for annotation in mq_annotations:
                    for label in annotation["labels"]:
                        min_ts = easg_video_ts[uid]["min_ts"]
                        max_ts = easg_video_ts[uid]["max_ts"]
                        start_ts = label["video_start_frame"]
                        end_ts = label["video_end_frame"]
                        if min_ts <= start_ts <= max_ts and min_ts <= end_ts <= max_ts:
                            label["overlap_ts"] = True
                if len(mq_annotations) > 0:
                    benchmark[item_to_annotate]["mq_annotations"] = mq_annotations
                break
        for video in nlq_videos:
            nlq_annotations = []
            if video["video_uid"] == uid:
                for clip in video["clips"]:
                    nlq_annotations += clip["annotations"]
                for annotation in nlq_annotations:
                    for query in annotation["language_queries"]:
                        min_ts = easg_video_ts[uid]["min_ts"]
                        max_ts = easg_video_ts[uid]["max_ts"]
                        start_ts = query["video_start_frame"]
                        end_ts = query["video_end_frame"]
                        if min_ts <= start_ts <= max_ts and min_ts <= end_ts <= max_ts:
                            query["overlap_ts"] = True
                if len(nlq_annotations) > 0:
                    benchmark[item_to_annotate]["nlq_annotations"] = nlq_annotations
                break
    return benchmark


def filter_benchmark(benchmark):
    for item in benchmark:
        if "mq_annotations" not in benchmark[item] and "nlq_annotations" not in benchmark[item]:
            benchmark.pop(item) 

def classify_queries(benchmark, candidate_labels=None):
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
    for item in benchmark:
        if "nlq_annotations" in benchmark[item]:
            video_uid = benchmark[item]["video_uid"]
            for annotation in benchmark[item]["nlq_annotations"]:
                annotation_uid = annotation["annotation_uid"]
                for query_item in annotation["language_queries"]:
                    if "overlap_ts" in query_item:
                        result = classifier(query_item["query"], candidate_labels)
                        # Determine the most likely category
                        top_category = result['labels'][0]
                        top_score = result['scores'][0]
                        
                        # Create a more readable result structure
                        query_item['query_label'] = top_category 
                        classification = {
                            'query': query_item["query"],
                            'classification': 'Type 1 (what I observed)' if top_category == candidate_labels[0] else 'Type 2 (what I did)',
                            'confidence': top_score,
                            'detailed_scores': dict(zip(result['labels'], result['scores'])),
                            'video_uid': video_uid,
                            'annotation_uid': annotation_uid 
                        }
                        
                        results.append(classification)
    return results

def create_new_train_set(classification_results, old_train):
    # Build a mapping of (query, annotation_uid) -> classification for quick lookup
    classification_map = {}
    for result in classification_results:
        query = result["query"]
        annotation_uid = result["annotation_uid"]
        classification = result["classification"]
        classification_map[(query, annotation_uid)] = classification
    
    for video in old_train["videos"]:
        for clip in video["clips"]:
            for annotation in clip["annotations"]:
                annotation_uid = annotation["annotation_uid"]
                indices_to_remove = []
                
                for i, query_item in enumerate(annotation["language_queries"]):
                    # Get the query text - might need to be adjusted based on actual structure
                    if "query" in query_item:
                        query_text = query_item["query"]
                    else:
                        print(f"Warning: query key not found in {query_item.keys()}")
                        continue
                    
                    # Check if this query is in our classification results
                    key = (query_text, annotation_uid)
                    if key in classification_map:
                        classification = classification_map[key]
                        # If it's a "what I observed" query, mark for removal
                        if "observed" in classification:
                            indices_to_remove.append(i)
                
                # Remove the marked queries (in reverse order to avoid index shifting)
                for i in sorted(indices_to_remove, reverse=True):
                    annotation["language_queries"].pop(i)

def main():
    parser = argparse.ArgumentParser(
                    prog='Classify NLQ queries',
                    description='What the program does'
    ) 

    parser.add_argument('--ego4d_path', required=True)
    parser.add_argument('--easg_path', required=True)
    parser.add_argument('--benchmark_path', required=True)
    parser.add_argument('--classification_path', required=True)
    args = parser.parse_args()

    global EGO4D_PATH
    global EASG_PATH
    EGO4D_PATH = args.ego4d_path
    EASG_PATH = args.easg_path

    # load moments annotations
    with open(f"{EGO4D_PATH}/moments_train.json", "r") as train_file:
        moments_train_data = json.load(train_file)
    with open(f"{EGO4D_PATH}/moments_val.json", "r") as val_file:
        moments_val_data = json.load(val_file)
    with open(f"{EGO4D_PATH}/moments_test_unannotated.json", "r") as unannot_file:
        moments_unannot_data = json.load(unannot_file)

    # load nlq annotations
    with open(f"{EGO4D_PATH}/nlq_train.json", "r") as train_file:
        nlq_train_data = json.load(train_file)
    with open(f"{EGO4D_PATH}/nlq_val.json", "r") as val_file:
        nlq_val_data = json.load(val_file)
    with open(f"{EGO4D_PATH}/nlq_test_unannotated.json", "r") as unannot_file:
        nlq_unannot_data = json.load(unannot_file)

    # load EASG annotations
    with open(f"{EASG_PATH}/EASG_unict_master_final.json", "r") as easg_file:
        easg_data = json.load(easg_file)

    # put toghether into a single list
    moments_videos = (
        moments_train_data["videos"]
        + moments_val_data["videos"]
        + moments_unannot_data["videos"]
    )
    nlq_videos = (
        nlq_train_data["videos"] + nlq_val_data["videos"] + nlq_unannot_data["videos"]
    )

    # gather moments video_uids into lists
    moments_video_uids = [video["video_uid"] for video in moments_videos]
    nlq_video_uids = [video["video_uid"] for video in nlq_videos]

    # gather easg video_uids into a list
    easg_video_uids = [easg_data[element]["video_uid"] for element in easg_data]

    filter_video_uids_duplicates(moments_video_uids, "moments_video_uids")
    filter_video_uids_duplicates(nlq_video_uids, "nlq_video_uids")
    filter_video_uids_duplicates(easg_video_uids, "easg_video_uids")

    print("==========OVERLAP MQ=============")
    moment_overlaps_uids = get_overlap_video_uids(moments_video_uids, easg_video_uids)
    get_num_queries_from_overlap_uids(
        moments_train_data["videos"], moment_overlaps_uids, easg_data, "moments_train_data"
    )
    get_num_queries_from_overlap_uids(
        moments_val_data["videos"], moment_overlaps_uids, easg_data, "moments_val_data"
    )
    get_num_queries_from_overlap_uids(moments_videos, moment_overlaps_uids, easg_data, "moments")

    print("==========OVERLAP NLQ============")
    nlq_overlaps_uids = get_overlap_video_uids(nlq_video_uids, easg_video_uids)
    get_num_queries_from_overlap_uids(
        nlq_train_data["videos"], nlq_overlaps_uids, easg_data, "nlq_train_data", is_nlq=True
    )
    get_num_queries_from_overlap_uids(
        nlq_val_data["videos"], nlq_overlaps_uids, easg_data, "nlq_val_data", is_nlq=True
    )
    get_num_queries_from_overlap_uids(nlq_videos, nlq_overlaps_uids, easg_data, "nlq", is_nlq=True)

    # creating benchmark
    total_overlaps_uids = moment_overlaps_uids + nlq_overlaps_uids
    benchmark = create_json_benchmark(
        total_overlaps_uids, easg_data, moments_videos, nlq_videos
    )
    
    print("=========CLASSIFICATION QUERIES==========")
    results = classify_queries(benchmark)
    with open(f"{args.benchmark_path}", "w") as benchmark_file:
        json.dump(benchmark, benchmark_file, indent=4) 
    
    with open(f"{args.classification_path}", "w") as queries_classification_file:
        json.dump(results, queries_classification_file, indent=4)
    print("output written into " + args.classification_path + "/queries_classification.json")
    
    # Analyze performance
    print("\n===== Analysis =====")
    type1_queries = [q for q in results 
                   if q['classification'] == 'Type 1 (what I observed)']
    type2_queries = [q for q in results 
                   if q['classification'] == 'Type 2 (what I did)']
    
    print(f"Type 1 (what I observed) queries: {len(type1_queries)}")
    print(f"Type 2 (what I did) queries: {len(type2_queries)}")
    print("benchmark effetively created")

    create_new_train_set(results, nlq_train_data)
    with open(f"{args.ego4d_path}/nlq_train_filtered.json", "w") as train_file:
        json.dump(nlq_train_data, train_file)
    print("new training data written into {args.ego4d_path}/nlq_train_filtered.json")


if __name__ == "__main__":
    main()
