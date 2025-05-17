import argparse
import json
import csv
import networkx as nx

BENCHMARK_PATH = "../benchmark.json"

def create_graph_memory(benchmark, path):
    lines = [["video_uid", "pre", "pnr", "post", "graph_txt"]]
    count_not_cw = 0
    for video in benchmark:
        video_uid = benchmark[video]["video_uid"]
        for graph in benchmark[video]["graphs"]:
            line = []
            line.append(video_uid)
            line.append(str(graph["pre"]))
            line.append(str(graph["pnr"]))
            line.append(str(graph["post"]))

            graph_txt = ""
            first_triplet = other_triplets = ""
            for triplet in graph["triplets"]:
                str_triplet = ""
                str_triplet += " - ".join(triplet)
                str_triplet += "; "
                if "CW" in str_triplet:
                    first_triplet += str_triplet
                else:
                    other_triplets += str_triplet
            graph_txt += first_triplet + other_triplets + "\n"
            if "CW" not in line:
                count_not_cw += 1
            line.append(graph_txt.strip())
            lines.append(line)

    with open(f"{path}/graphs.csv", "w", newline='') as graph_file:
        writer = csv.writer(graph_file, lineterminator="\n")
        writer.writerows(lines)

    print("file graphs.csv written")
    print("lines with no CW: " + str(count_not_cw))
    return lines

def create_graph_memory_extended(graphs, benchmark, path):
    lines = [["video_uid", "pre", "pnr", "post", "graph_txt"]]
    count_not_cw = 0
    for graph in graphs:
        if graph in benchmark:
            continue
        video_uid = graphs[graph]["video_uid"]
        for graph in graphs[graph]["graphs"]:
            line = []
            line.append(video_uid)
            line.append(str(graph["pre"]))
            line.append(str(graph["pnr"]))
            line.append(str(graph["post"]))

            graph_txt = ""
            first_triplet = other_triplets = ""
            for triplet in graph["triplets"]:
                str_triplet = ""
                str_triplet += " - ".join(triplet)
                str_triplet += "; "
                if "CW" in str_triplet:
                    first_triplet += str_triplet
                else:
                    other_triplets += str_triplet
            graph_txt += first_triplet + other_triplets + "\n"
            if "CW" not in line:
                count_not_cw += 1
            line.append(graph_txt.strip())
            lines.append(line)

    with open(f"{path}/graphs_extended.csv", "w", newline='') as graph_file:
        writer = csv.writer(graph_file, lineterminator="\n")
        writer.writerows(lines)

    print("file graphs.csv written")
    print("lines with no CW: " + str(count_not_cw))
    print("total graphs: " + str(len(lines)-1))

def main(benchmark_path, graphs_path, write_path):
    # load graphs from benchmark
    with open(benchmark_path, "r") as benchmark_file:
        benchmark = json.load(benchmark_file)

    # load all graphs for extended version
    with open(graphs_path, "r") as graphs_file:
        graphs = json.load(graphs_file)

    # write file
    create_graph_memory(benchmark, write_path)
    create_graph_memory_extended(graphs, benchmark, write_path)

if __name__ == '__main__':
    # Create parser with description
    parser = argparse.ArgumentParser(
        description='Process language model responses for Ego4D NLQ benchmark'
    )
    
    # Add required arguments
    parser.add_argument(
        '--benchmark_path',
        type=str,
        required=True,
        help='Path to the CSV file containing language model responses'
    )
    
    parser.add_argument(
        '--graphs_path',
        type=str,
        required=True,
        help='Path where the processed data should be written'
    )
    
    parser.add_argument(
        '--write_path',
        type=str,
        required=True,
        help='Path where the processed data should be written'
    )
    # Parse arguments
    args = parser.parse_args()
    main(args.benchmark_path, args.graphs_path, args.write_path)
