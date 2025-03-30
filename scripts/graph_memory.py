import json
import csv
import networkx as nx

BENCHMARK_PATH = "../benchmark.json"

def create_graph_memory(benchmark):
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

    with open("graphs.csv", "w", newline='') as graph_file:
        writer = csv.writer(graph_file, lineterminator="\n")
        writer.writerows(lines)

    print("file graphs.csv written")
    print("lines with no CW: " + str(count_not_cw))

def main():
    # load graphs from benchmark
    with open(BENCHMARK_PATH, "r") as benchmark_file:
        benchmark = json.load(benchmark_file)

    # write file
    create_graph_memory(benchmark)


if __name__ == '__main__':
    main()
