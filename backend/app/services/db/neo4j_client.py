from neo4j import GraphDatabase
import os

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

class Neo4jService:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def merge_account_post(self, account_data: dict, post_data: dict):
        query = """
        MERGE (a:Account {id: $account_id})
        ON CREATE SET a.username = $username, a.created_at = $account_created_at, a.followers = $followers
        MERGE (p:Post {id: $post_id})
        ON CREATE SET p.text = $text, p.platform = $platform
        MERGE (a)-[r:POSTED]->(p)
        RETURN a, r, p
        """
        with self.driver.session() as session:
            result = session.run(
                query,
                account_id=account_data["author_id"],
                username=account_data["author_username"],
                account_created_at=account_data.get("created_at"),
                followers=account_data.get("followers_count", 0),
                post_id=post_data["post_id"],
                text=post_data["text"],
                platform=post_data["platform"]
            )
            return result.single()

    def get_propagation_subgraph(self, post_id: str):
        query = """
        MATCH (a:Account)-[r:POSTED|RETWEETED]->(p:Post {id: $post_id})
        RETURN a, r, p
        """
        # Formats the result as nodes and edges for the frontend visualization
        with self.driver.session() as session:
            result = session.run(query, post_id=post_id)
            nodes = []
            links = []
            for record in result:
                account = record["a"]
                post = record["p"]
                rel = record["r"]
                nodes.append({"id": account["id"], "label": "Account", "username": account.get("username")})
                nodes.append({"id": post["id"], "label": "Post"})
                links.append({"source": account["id"], "target": post["id"], "type": type(rel).__name__})
            return {"nodes": nodes, "links": links}

neo4j_service = Neo4jService()
