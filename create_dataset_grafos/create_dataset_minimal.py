# =============================================================================
# 
#  Title:           Create each dataframe .pkl based in files .csv
#  Description:     Is a firt step, it create each dataframe by each dataset
#  Version:         V6
#  Author:          cbarreto
# 
# =============================================================================

import pandas as pd
from tabulate import tabulate
import networkx as nx
from tqdm import tqdm
from pathlib import Path

NAME_COLUMN = "text_id"
NAME_GRAPH_MINIMAL = "_Minimal_Grafo.pkl"
RESULT_FILE = "minimal_v6"
DATASET_SOURCE = "MINIMAL"

PROJECT_DIR = Path(__file__).resolve().parent
RESULT_DIR = PROJECT_DIR.parent / "results"
DATA_DIR = PROJECT_DIR.parent.parent / "data"

result_dir = RESULT_DIR / RESULT_FILE
result_dir.mkdir(parents=True, exist_ok=True) 

result_path = str(result_dir) + "/"
path_minimal = str(DATA_DIR / DATASET_SOURCE) + "/"

# Cargar 0 CSV
# Componente
dfv_train = pd.read_csv(path_minimal + "component_train.csv")
dfv_test = pd.read_csv(path_minimal + "component_test.csv")
dfv_value = pd.read_csv(path_minimal + "component_val.csv")
# Relações
dfr_train = pd.read_csv(path_minimal + "relation_train.csv")
dfr_test = pd.read_csv(path_minimal + "relation_test.csv")
dfr_val = pd.read_csv(path_minimal + "relation_val.csv")

# Misturamos todo
dfc = pd.concat(
    [dfv_train, dfv_test, dfv_value],
    ignore_index=True
)
dfr = pd.concat(
    [dfr_train, dfr_test, dfr_val],
    ignore_index=True
)

# Lista de datasets conhecidos
DATASETS = ["CDCP", "AAEC", "ArGPT", "MTC", "AASD", "AbstRCT_glaucoma", "AbstRCT_mixed", "AbstRCT_neoplasm",
            "ACSP", "AMP", "USD",
            ]

def extraer_dataset(text_id):
    for dataset in DATASETS:
        if text_id.startswith(dataset):
            return dataset
    return "unknown"

# Faz um conteo de registros de cada dataset
conteo = (
    dfc[NAME_COLUMN]
    .drop_duplicates()
    .map(extraer_dataset)
    .value_counts()
    .reset_index()
)

conteo.columns = ["valor", "cantidad"]

conteo["porcentaje"] = (
    conteo["cantidad"] / len(dfc[NAME_COLUMN].drop_duplicates()) * 100
).round(2)

print(tabulate(conteo.reset_index(), headers='keys', tablefmt='rounded_outline', showindex=False))
total = conteo["cantidad"].sum()
print("Total:", total)

def get_dfc_dataset_sumary(indice_tableta_dataset):
    name_dataset = conteo["valor"][indice_tableta_dataset]

    # Só ids dos componentes
    dfc_name_dataset = dfc[dfc[NAME_COLUMN].str.contains(name_dataset, na=False)].copy()
    dfc_name_dataset_summary = (
        dfc_name_dataset.groupby(NAME_COLUMN)
        .size()
        .reset_index(name="seg")
    )
    return dfc_name_dataset_summary

# Obtener o nó por text_id
def get_nodes(text_id):
    dfc_filter = dfc[dfc[NAME_COLUMN].str.contains(text_id, na=False)].copy()
    return dfc_filter
# Obtener as relações por text_id
def get_edges(text_id):
    dfr_filter = dfr[dfr[NAME_COLUMN] == text_id]
    dfr_filter = dfr_filter.dropna()
    return dfr_filter

# Obter dados para crear um grafo
def get_data_graph(dfc_component, dfr_relation):

    dfc_component = dfc_component.rename(columns={
        "label": "labels_component",
        "minimalist_labels": "minimalist_labels_component"
    })

    dfr_relation = dfr_relation.rename(columns={
        "label": "labels_relation",
    })
    
    dfr_relation = dfr_relation.merge(
        dfc_component[['component_id', 'labels_component', 'minimalist_labels_component']],
        left_on='source_id',
        right_on='component_id',
        how='left'
    )

    dfr_relation = dfr_relation.rename(columns={
        "labels_component": "label_component_source",
        "minimalist_labels_component": "minimal_label_component_source",

    })

    dfr_relation = dfr_relation.merge(
        dfc_component[['component_id', 'labels_component', 'minimalist_labels_component']],
        left_on='target_id',
        right_on='component_id',
        how='left'
    )

    dfr_relation = dfr_relation.rename(columns={
        "labels_component": "label_component_target",
        "minimalist_labels_component": "minimal_label_component_target",

    })

    # Seleccionar solo las columnas que necesitas
    df_merged = dfr_relation[[
        "minimalist_labels",
        "labels_relation",
        "source_id",
        "label_component_source",
        "minimal_label_component_source",
        "target_id",
        "label_component_target",
        "minimal_label_component_target"
    ]]

    return df_merged

# Creação do grafo
def crear_grafo(df_nodes, df_graph):  
    # Crear grafo dirigido
    G = nx.DiGraph()
    
    # 1. Agregar todos los nodos
    for _, row in df_nodes.iterrows():
        G.add_node(
            row["component_id"],
            component=row["minimalist_labels"]
        )
    # 2. Agregar las relaciones
    for _, row in df_graph.iterrows():
        G.add_edge(row["target_id"], row["source_id"], label=row["minimalist_labels"])

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    n_isolates = nx.number_of_isolates(G)
    n_comp = nx.number_weakly_connected_components(G)
    n_root = len([n for n, d in G.in_degree() if d == 0])
    is_directed_acyclic_graph = nx.is_directed_acyclic_graph(G)
    is_connected = nx.is_weakly_connected(G)
    is_tree = nx.is_tree(G)
    is_arborescence = nx.is_arborescence(G)
    is_forest = nx.is_forest(G)
    return G, n_nodes, n_edges, n_isolates, n_comp, n_root, is_directed_acyclic_graph, is_connected, is_tree, is_arborescence, is_forest

# ------------------------------------------------------------------
# Processo
# ------------------------------------------------------------------
for index, row in tqdm(conteo.iterrows(), total=len(conteo)):
    name_graph = row['valor'] + NAME_GRAPH_MINIMAL
    dfc_name_dataset_summary = get_dfc_dataset_sumary(indice_tableta_dataset=index)
    info = "info"
    g = "graph"
    n_node = "n_nodes"
    n_edge = "n_edges"
    n_isol = "n_isolates"
    n_comp = "n_comp"
    n_root = "n_root"
    is_acyclic = "is_acyclic"
    is_connected = "is_connected"
    is_tree = "is_tree"
    is_arborescence = "is_arborescence"
    is_forest = "is_forest"

    dfc_name_dataset_summary[info] = None
    dfc_name_dataset_summary[g] = None
    dfc_name_dataset_summary[n_node] = None
    dfc_name_dataset_summary[n_edge] = None
    dfc_name_dataset_summary[n_isol] = None
    dfc_name_dataset_summary[n_comp] = None
    dfc_name_dataset_summary[n_root] = None
    dfc_name_dataset_summary[is_acyclic] = None
    dfc_name_dataset_summary[is_connected] = None
    dfc_name_dataset_summary[is_tree] = None
    dfc_name_dataset_summary[is_arborescence] = None
    dfc_name_dataset_summary[is_forest] = None

    for idx, component_id in dfc_name_dataset_summary[NAME_COLUMN].items():
        df_nodes = get_nodes(component_id)
        df_edges = get_edges(component_id)
        df_graph = get_data_graph(df_nodes, df_edges)
        graph, n_nodes, n_edges, n_isolates, n_compts, n_rootes, acyclic, connected, tree, arborescence, forest = crear_grafo(df_nodes, df_graph)
        dfc_name_dataset_summary.at[idx, info] = df_graph
        dfc_name_dataset_summary.at[idx, g] = graph
        dfc_name_dataset_summary.at[idx, n_node] = n_nodes
        dfc_name_dataset_summary.at[idx, n_edge] = n_edges
        dfc_name_dataset_summary.at[idx, n_isol] = n_isolates
        dfc_name_dataset_summary.at[idx, n_comp] = n_compts
        dfc_name_dataset_summary.at[idx, n_root] = n_rootes
        dfc_name_dataset_summary.at[idx, is_acyclic] = acyclic
        dfc_name_dataset_summary.at[idx, is_connected] = connected
        dfc_name_dataset_summary.at[idx, is_tree] = tree
        dfc_name_dataset_summary.at[idx, is_arborescence] = arborescence
        dfc_name_dataset_summary.at[idx, is_forest] = forest
    dfc_name_dataset_summary.to_pickle(result_path + name_graph)

