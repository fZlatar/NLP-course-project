import torch
import time
import re
from datetime import datetime
from typing import Any
from bertopic import BERTopic
from scipy.spatial.distance import cosine
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from umap import UMAP


class Comment:
    def __init__(
            self,
            comment_id: str,
            body: str,
            score: int,
            created_utc: datetime,
            author: str,
            topics: list[str] = None,
            similarity_to_post: float = None,
            emotion: str = None,
            emotion_confidence: float = None,
            toxicity_scores: dict[str, float] = None,
            is_toxic: bool = None
    ):
        self.comment_id = comment_id
        self.body = body
        self.score = score
        self.created_utc = created_utc
        self.author = author
        if topics:
            self.topics = topics
        else:
            self.topics: list[str] = []
        if similarity_to_post:
            self.similarity_to_post = similarity_to_post
        else:
            self.similarity_to_post = -1.0
        if emotion:
            self.emotion = emotion
        else:
            self.emotion: str = ""
        if emotion_confidence:
            self.emotion_confidence = emotion_confidence
        else:
            self.emotion_confidence: float = -1.0
        if toxicity_scores:
            self.toxicity_scores = toxicity_scores
        else:
            self.toxicity_scores: dict[str, float] = {}
        if is_toxic is not None:
            self.is_toxic = is_toxic
        else:
            self.is_toxic: bool = False


    def to_dict(self) -> dict:
        return {
            "comment_id": self.comment_id,
            "body": self.body,
            "score": self.score,
            "created_utc": self.created_utc.timestamp(),
            "author": self.author,
            "topics": self.topics,
            "similarity_to_post": self.similarity_to_post,
            "emotion": self.emotion,
            "emotion_confidence": self.emotion_confidence,
            "toxicity_scores": self.toxicity_scores,
            "is_toxic": self.is_toxic
        }


class Post:
    def __init__(
            self,
            post_id: str,
            title: str,
            selftext: str,
            created_utc:
            datetime,
            score: int,
            num_comments: int,
            url: str,
            comments: list[Comment],
            topics: list[str] = None,
            toxicity_scores: dict[str, float] = None,
            is_toxic: bool = None
    ):
        self.post_id = post_id
        self.title = title
        self.selftext = selftext
        self.created_utc = created_utc
        self.score = score
        self.num_comments = num_comments
        self.url = url
        self.comments = comments
        if topics:
            self.topics = topics
        else:
            self.topics: list[str] = []
        if toxicity_scores:
            self.toxicity_scores = toxicity_scores
        else:
            self.toxicity_scores: dict[str, float] = {}
        if is_toxic is not None:
            self.is_toxic = is_toxic
        else:
            self.is_toxic: bool = False

    def to_dict(self) -> dict:
        return {
            "post_id": self.post_id,
            "title": self.title,
            "selftext": self.selftext,
            "created_utc": self.created_utc.timestamp(),
            "score": self.score,
            "num_comments": self.num_comments,
            "url": self.url,
            "comments": [comment.to_dict() for comment in self.comments],
            "topics": self.topics,
            "toxicity_scores": self.toxicity_scores,
            "is_toxic": self.is_toxic
        }


class PipelineStage:
    def __init__(self, name):
        self.name = name

    def run(self, dataset: list[Post]) -> list[Post]:
        print(f"Running stage: {self.name}")
        t0 = time.time()
        result = self.process(dataset)
        t1 = time.time()
        print(f"Completed stage: {self.name} in {t1 - t0:.2f} seconds")
        return result

    def process(self, dataset: list[Post]) -> list[Post]:
        raise NotImplementedError("Subclasses should implement this method")


class Pipeline:
    def __init__(self):
        self.stages = []

    def add_stage(self, stage: PipelineStage):
        self.stages.append(stage)

    def run(self, initial_dataset: list[Post]) -> list[Post]:
        print("Starting pipeline execution")
        t0 = time.time()
        dataset = initial_dataset
        for stage in self.stages:
            dataset = stage.run(dataset)
        t1 = time.time()
        print(f"Pipeline execution completed in {t1 - t0:.2f} seconds")
        return dataset


class CleaningStage(PipelineStage):
    def __init__(self):
        super().__init__("Cleaning")

    def process(self, dataset: list[Post]) -> list[Post]:
        url_pattern = re.compile(r"http\S+|www\S+")
        markdown_pattern = re.compile(r"\[.*?]\(.*?\)")
        multi_space = re.compile(r"\s+")

        def clean_text(text: str) -> str:
            if not text:
                return ""

            text = text.lower()

            if text.strip() in {"[deleted]", "[removed]"}:
                return ""

            text = url_pattern.sub("", text)
            text = markdown_pattern.sub("", text)
            text = text.replace("*", "").replace("_", "").replace("`", "")
            text = multi_space.sub(" ", text)

            return text.strip()

        for post in dataset:
            post.title = clean_text(post.title)
            post.selftext = clean_text(post.selftext)

            for comment in post.comments:
                comment.body = clean_text(comment.body)

        return dataset


class QualityStage(PipelineStage):
    def __init__(self, min_comment_length: int = 15, min_post_length: int = 20, min_comments: int = 3):
        super().__init__("Quality")
        self.min_comment_length = min_comment_length
        self.min_post_length = min_post_length
        self.min_comments = min_comments

    def process(self, dataset: list[Post]) -> list[Post]:
        filtered_posts = []

        for post in dataset:
            post_text = f"{post.title} {post.selftext}".strip()

            if len(post_text) < self.min_post_length:
                continue

            if post.num_comments < self.min_comments:
                continue

            good_comments = []
            for comment in post.comments:
                if not comment.body:
                    continue

                if len(comment.body) < self.min_comment_length:
                    continue

                if comment.author:
                    author = comment.author.lower()
                    if "bot" in author or author in {"automoderator"}:
                        continue

                good_comments.append(comment)

            post.comments = good_comments
            filtered_posts.append(post)

        return filtered_posts


class TopicsStage(PipelineStage):
    def __init__(self, top_k: int = 4, n_clusters: int = 500):
        super().__init__("Topics")
        self.top_k = top_k
        self.n_clusters = n_clusters

    def process(self, dataset: list[Post]) -> list[Post]:
        documents: list[str] = []
        references: list[Post | Comment] = []

        for post in dataset:
            text = f"{post.title} {post.selftext}".strip()
            documents.append(text)
            references.append(post)

            for comment in post.comments:
                documents.append(comment.body)
                references.append(comment)

        if not documents:
            return dataset

        embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device="mps")
        # noinspection SpellCheckingInspection
        umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='euclidean')
        cluster_model = KMeans(n_clusters=self.n_clusters)
        vectorizer = CountVectorizer(stop_words="english")

        model = BERTopic(
            embedding_model=embedding_model,
            vectorizer_model=vectorizer,
            umap_model=umap_model,
            hdbscan_model=cluster_model,
            calculate_probabilities=False,
            verbose=True
        )

        topics, _ = model.fit_transform(documents)

        labels: dict[int, list[str]] = {}
        for topic_id in model.get_topics():
            topic_id = int(topic_id)
            if topic_id == -1:
                continue
            words = model.get_topic(topic_id)
            if words:
                top_words: list[str] = []
                for i, (w, _) in enumerate(words):
                    if i >= self.top_k:
                        break
                    top_words.append(w)
                labels[topic_id] = top_words

        for ref, topic_id in zip(references, topics):
            if topic_id == -1:
                ref.topics = ["outlier"]
                continue
            ref.topics = labels.get(topic_id, ["outlier"])

        topic_embeddings = model.topic_embeddings_

        for post in dataset:
            post_topic_id = topics[references.index(post)]
            for comment in post.comments:
                comment_topic_id = topics[references.index(comment)]
                if post_topic_id == -1 or comment_topic_id == -1:
                    comment.similarity_to_post = 0.0
                    continue

                post_emb = topic_embeddings[post_topic_id]
                comment_emb = topic_embeddings[comment_topic_id]
                comment.similarity_to_post = float(1 - cosine(post_emb, comment_emb))

        return dataset


class EmotionStage(PipelineStage):
    def __init__(self, batch_size: int = 128):
        super().__init__("Emotion")
        self.batch_size = batch_size

    def process(self, dataset: list[Post]) -> list[Post]:
        comments: list[Comment] = []
        texts: list[str] = []

        for post in dataset:
            for comment in post.comments:
                comments.append(comment)
                texts.append(comment.body)

        if not texts:
            return dataset

        classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=1,
            device="mps"
        )

        results = classifier(
            texts,
            truncation=True,
            max_length=256,
            batch_size=self.batch_size
        )

        for comment, result in zip(comments, results):
            result: list[dict[str, Any]] = result
            comment.emotion = result[0]["label"]
            comment.emotion_confidence = float(result[0]["score"])

        return dataset


class ToxicityStage(PipelineStage):
    def __init__(self, batch_size: int = 64, threshold: float = 0.5):
        super().__init__("Toxicity")
        self.batch_size = batch_size
        self.threshold = threshold

    def process(self, dataset: list[Post]) -> list[Post]:
        model_name = "ujjawalsah/bert-toxicity-classifier"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)

        texts = []
        refs = []

        for post in dataset:
            post_text = f"{post.title} {post.selftext}".strip()
            if post_text:
                texts.append(post_text)
                refs.append(("post", post))
            for comment in post.comments:
                if comment.body:
                    texts.append(comment.body)
                    refs.append(("comment", comment))

        all_outputs = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i: i + self.batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )
            with torch.no_grad():
                logits = model(**enc).logits
                probs = torch.sigmoid(logits)
                all_outputs.extend(probs.tolist())

        labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

        for (rtype, obj), prob_list in zip(refs, all_outputs):
            obj.toxicity_scores = {labels[i]: float(prob_list[i]) for i in range(len(prob_list))}
            obj.is_toxic = any(score >= self.threshold for score in prob_list)

        return dataset