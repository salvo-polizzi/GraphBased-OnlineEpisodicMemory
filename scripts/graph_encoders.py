import networkx as nx


def check_CW_exists(triplets):
    for triplet in triplets:
        if triplet[0] == "CW":
            return

    verbs = []
    for triplet in triplets:
        if triplet[0] not in verbs:
            verbs.append(triplet[0])
    for verb in verbs:
        triplets.append(["CW", "verb", verb])


def graph_txt_to_nx(graph_txt):
    graph = nx.DiGraph()

    triplets = graph_txt.split(";")
    triplets_list = [triplet.split("-") for triplet in triplets if triplet != ""]
    triplets_lists = [
        [item.strip() for item in tripl_list] for tripl_list in triplets_list
    ]
    check_CW_exists(triplets_lists)

    nodes_link = {}
    for triplet in triplets_lists:
        # for each node it is used a list of edges with related attribute
        nodes_link.setdefault(triplet[0], []).append((triplet[2], triplet[1]))
    # print(nodes_link)

    graph.add_nodes_from(list(nodes_link.keys()))
    for node in nodes_link:
        for node_linked_couple in nodes_link[node]:
            attribute = ""
            if node_linked_couple[1] == "verb":
                attribute = "action"
            elif node_linked_couple[1] == "dobj":
                attribute = "direct object"
            else:
                attribute = node_linked_couple[1]
            graph.add_edge(
                node,
                node_linked_couple[0],
                attr=attribute,
            )

    return graph


def triplet_encoder(G, index, pre, pnr, post):
    output = f"G({index}):\n"
    for i, j in G.edges():
        output += f"({i}, {G[i][j]["attr"]}, {j}),\n"
    output += f"(PRE frame={pre}, PNR frame={pnr}, POST frame={post})\n"
    return output.strip()


def incident_encoder(G, index, pre, pnr, post):
    output = f"G({index}):\n"
    nodes = list(G.nodes())
    output += f"G describes a graph among {", ".join(nodes)}.\nIn this graph:\n"

    # first list CW connections
    for node in nodes:
        if len(list(G.neighbors(node))) > 0:
            adjs = [f"{neigh} ({G[node][neigh]['attr']})" for neigh in G.adj[node]]
            output += f"{node} is connected to {', '.join(adjs)}.\n"

    output += f"(PRE frame={pre}, PNR frame={pnr}, POST frame={post})"
    return output
