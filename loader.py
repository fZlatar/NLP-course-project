import json
from datetime import datetime

from domain import Post, Comment


def load_dataset(file_path: str) -> list[Post]:
    with open(file_path, "r", encoding="utf-8") as f:
        dataset_json = json.load(f)

    dataset: list[Post] = []
    for post_json in dataset_json:
        post_id = post_json["post_id"]
        title = post_json["title"]
        selftext = post_json["selftext"]
        created_utc = datetime.fromtimestamp(post_json["created_utc"])
        score = post_json["score"]
        num_comments = post_json["num_comments"]
        url = post_json["url"]

        topics = post_json["topics"]
        toxicity_scores = post_json["toxicity_scores"]
        is_toxic = post_json["is_toxic"]

        comments: list[Comment] = []
        for comment_json in post_json["comments"]:
            comment_id = comment_json["comment_id"]
            body = comment_json["body"]
            comment_score = comment_json["score"]
            comment_created_utc = datetime.fromtimestamp(comment_json["created_utc"])
            author = comment_json["author"]

            comment_topics = comment_json["topics"]
            similarity_to_post = comment_json["similarity_to_post"]
            emotion = comment_json["emotion"]
            emotion_confidence = comment_json["emotion_confidence"]
            comment_toxicity_scores = comment_json["toxicity_scores"]
            comment_is_toxic = comment_json["is_toxic"]

            comments.append(Comment(
                comment_id=comment_id,
                body=body,
                score=comment_score,
                created_utc=comment_created_utc,
                author=author,
                topics=comment_topics,
                similarity_to_post=similarity_to_post,
                emotion=emotion,
                emotion_confidence=emotion_confidence,
                toxicity_scores=comment_toxicity_scores,
                is_toxic=comment_is_toxic
            ))

        dataset.append(Post(
            post_id=post_id,
            title=title,
            selftext=selftext,
            created_utc=created_utc,
            score=score,
            num_comments=num_comments,
            url=url,
            comments=comments,
            topics=topics,
            toxicity_scores=toxicity_scores,
            is_toxic=is_toxic
        ))

    return dataset


def save_dataset(file_path: str, dataset: list[Post]) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump([post.to_dict() for post in dataset], f, ensure_ascii=False, indent=3)