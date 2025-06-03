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


def get_name_objects(graphs_txt):
    if not isinstance(graphs_txt, list):
        return []
    graphs_obj_names = []
    
    for graph_txt in graphs_txt:
        G = graph_txt_to_nx(graph_txt) 
        graph_items = set()
        for node in G.nodes():
            for successor in G.successors(node):
                edge_attr = G[node][successor]["attr"]
                if edge_attr != "action":
                    if successor in ["both hands", "left hand", "right hand"]:
                        continue
                    graph_items.add(successor) 
        items_str = ", ".join(graph_items)
        graphs_obj_names.append(items_str)
    return graphs_obj_names

def get_verb_object_pairs(graphs_txt):
    if not isinstance(graphs_txt, list):
        return []
    graphs_obj_verbs = []
    
    for graph_txt in graphs_txt:
        G = graph_txt_to_nx(graph_txt) 
        graph_items = set()
        for node in G.nodes():
            for successor in G.successors(node):
                edge_attr = G[node][successor]["attr"]
                if edge_attr != "action":
                    if successor in ["both hands", "left hand", "right hand"]:
                        continue
                    verb_obj = "(" + node + ", " + successor + ")"
                    graph_items.add(verb_obj) 
        items_str = ", ".join(graph_items)
        graphs_obj_verbs.append(items_str)
    return graphs_obj_verbs

def get_triplets(graphs_txt):
    if not isinstance(graphs_txt, list):
        return []
    graphs_triplets = []

    for graph_txt in graphs_txt:
        G = graph_txt_to_nx(graph_txt)
        triplet_str = ""
        for i, j in G.edges():
            triplet_str += f"({i}, {G[i][j]["attr"]}, {j}), "
        graphs_triplets.append(triplet_str.strip())

    return graphs_triplets
        
def get_incidents(graphs_txt):
    if not isinstance(graphs_txt, list):
        return []
    graphs_incidents = []

    for graph_txt in graphs_txt:
        G = graph_txt_to_nx(graph_txt)
        nodes = list(G.nodes())
        incident_str = f"G describes a graph among {", ".join(nodes)}.\nIn this graph:\n"

        # first list CW connections
        for node in nodes:
            if len(list(G.neighbors(node))) > 0:
                adjs = [f"{neigh} ({G[node][neigh]['attr']})" for neigh in G.adj[node]]
                incident_str += f"{node} is connected to {', '.join(adjs)}.\n"
        graphs_incidents.append(incident_str.strip())

    return graphs_incidents


def triplet_encoder(graph_txt, pre, pnr, post):
    G = graph_txt_to_nx(graph_txt)
    output = f"Graph:\n"
    for i, j in G.edges():
        output += f"({i}, {G[i][j]["attr"]}, {j}),\n"
    output += f"(PRE frame={pre}, PNR frame={pnr}, POST frame={post})\n"
    return output.strip()


def incident_encoder(graph_txt, pre, pnr, post):
    G = graph_txt_to_nx(graph_txt)
    output = f"Graph:\n"
    nodes = list(G.nodes())
    output += f"G describes a graph among {", ".join(nodes)}.\nIn this graph:\n"

    # first list CW connections
    for node in nodes:
        if len(list(G.neighbors(node))) > 0:
            adjs = [f"{neigh} ({G[node][neigh]['attr']})" for neigh in G.adj[node]]
            output += f"{node} is connected to {', '.join(adjs)}.\n"

    output += f"(PRE frame={pre}, PNR frame={pnr}, POST frame={post})"
    return output
