import kuzu
import json
import hashlib

HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <title>Knowledge Graph Visualization</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style type="text/css">
        body, html { font-family: sans-serif; height: 100%; margin: 0; padding: 0; }
        #mynetwork { width: 100%; height: 100%; border: 1px solid lightgray; }
    </style>
</head>
<body>
<div id="mynetwork"></div>

<script type="text/javascript">
    // Extracted Data
    var nodes = new vis.DataSet(__NODES__);
    var edges = new vis.DataSet(__EDGES__);

    var container = document.getElementById('mynetwork');
    var data = { nodes: nodes, edges: edges };
    var options = {
        nodes: {
            shape: 'dot',
            size: 16,
            font: { size: 14 }
        },
        edges: {
            font: { size: 10, align: 'middle' },
            arrows: { to: { enabled: true, scaleFactor: 0.5 } }
        },
        physics: {
            forceAtlas2Based: {
                gravitationalConstant: -26,
                centralGravity: 0.005,
                springLength: 230,
                springConstant: 0.18
            },
            maxVelocity: 146,
            solver: 'forceAtlas2Based',
            timestep: 0.35,
            stabilization: { iterations: 150 }
        }
    };
    var network = new vis.Network(container, data, options);
</script>
</body>
</html>
"""

def get_node_id(name: str, prefix: str = "") -> str:
    return f"{prefix}_{hashlib.md5(name.encode()).hexdigest()[:8]}"

def export_html(db_path="./data/kuzu/graph.db", output_path="./kg_viz.html"):
    db = kuzu.Database(db_path)
    conn = kuzu.Connection(db)
    
    nodes_dict = {}
    edges_list = []
    
    # 1. Extract Documents & Entities from MENTIONS
    mentions_res = conn.execute("MATCH (d:Document)-[r:MENTIONS]->(e:Entity) RETURN d.doc_id, e.name, e.label")
    while mentions_res.has_next():
        row = mentions_res.get_next()
        doc_full_id = row[0]
        doc_short = doc_full_id[:8]
        entity_name = row[1].replace('"', '')
        entity_label = row[2]
        
        doc_node_id = get_node_id(doc_full_id, "doc")
        ent_node_id = get_node_id(entity_name, "ent")
        
        # Add Document Node
        if doc_node_id not in nodes_dict:
            nodes_dict[doc_node_id] = {
                "id": doc_node_id, 
                "label": f"Doc: {doc_short}", 
                "group": "Document",
                "color": "#97C2FC",
                "shape": "box"
            }
            
        # Add Entity Node
        if ent_node_id not in nodes_dict:
            nodes_dict[ent_node_id] = {
                "id": ent_node_id, 
                "label": f"{entity_name}\n({entity_label})", 
                "group": entity_label,
                "color": "#FB7E81"
            }
            
        # Add MENTIONS Edge
        edges_list.append({
            "from": doc_node_id,
            "to": ent_node_id,
            "label": "MENTIONS",
            "color": { "color": "#cccccc" },
            "length": 150
        })

    # 2. Extract CO_OCCURS_WITH 
    co_occurs_res = conn.execute("MATCH (e1:Entity)-[r:CO_OCCURS_WITH]->(e2:Entity) RETURN e1.name, e2.name")
    while co_occurs_res.has_next():
        row = co_occurs_res.get_next()
        e1_name = row[0].replace('"', '')
        e2_name = row[1].replace('"', '')
        
        e1_id = get_node_id(e1_name, "ent")
        e2_id = get_node_id(e2_name, "ent")
        
        edges_list.append({
            "from": e1_id,
            "to": e2_id,
            "label": "CO_OCCURS",
            "color": { "color": "#FFA500", "opacity": 0.4 },
            "dashes": True,
            "length": 250
        })

    # 3. Extract SEMANTIC_REL
    try:
        sem_res = conn.execute("MATCH (e1:Entity)-[r:SEMANTIC_REL]->(e2:Entity) RETURN e1.name, r.action, e2.name")
        while sem_res.has_next():
            row = sem_res.get_next()
            e1_name = row[0].replace('"', '')
            action = row[1]
            e2_name = row[2].replace('"', '')
            
            e1_id = get_node_id(e1_name, "ent")
            e2_id = get_node_id(e2_name, "ent")
            
            edges_list.append({
                "from": e1_id,
                "to": e2_id,
                "label": action,
                "color": { "color": "#9b59b6" },
                "font": { "color": "#8e44ad", "background": "white" },
                "arrows": "to",
                "length": 200,
                "width": 2
            })
    except RuntimeError as e:
        # Table might not exist if no semantic relations were ever found
        pass

    nodes_list = list(nodes_dict.values())
    
    html_content = HTML_TEMPLATE.replace("__NODES__", json.dumps(nodes_list)).replace("__EDGES__", json.dumps(edges_list))
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    print(f"Interactive interactive graph exported successfully to: {output_path}")

if __name__ == "__main__":
    export_html()
