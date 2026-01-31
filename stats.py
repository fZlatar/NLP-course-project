from loader import load_dataset
from collections import Counter, defaultdict
import numpy as np

dataset = load_dataset("processed_dataset.json")

all_topics = []
emotion_counter = Counter()
similarities = []

post_scores = []
post_num_comments = []
comment_scores = []
comment_lengths = []

toxicity_sums = defaultdict(list)
toxicity_counts = defaultdict(int)

num_of_comments = 0
total_words = 0

for post in dataset:
    all_topics.extend(post.topics)
    post_scores.append(post.score)
    post_num_comments.append(len(post.comments))

    num_of_comments += len(post.comments)

    post_text = f"{post.title} {post.selftext}".strip()
    total_words += len(post_text.split())

    for comment in post.comments:
        all_topics.extend(comment.topics)
        comment_scores.append(comment.score)
        comment_lengths.append(len(comment.body.split()))
        total_words += len(comment.body.split())

        if comment.emotion:
            emotion_counter[comment.emotion] += 1

        if comment.similarity_to_post >= 0:
            similarities.append(comment.similarity_to_post)

        for k, v in comment.toxicity_scores.items():
            toxicity_sums[k].append(v)
            if v >= 0.5:
                toxicity_counts[k] += 1

def print_stats(name, values):
    if not values:
        print(f"{name}: No data")
        return
    arr = np.array(values)
    print(f"{name}:")
    print(f"  Average: {np.mean(arr):.2f}")
    print(f"  Median: {np.median(arr):.2f}")
    print(f"  Min: {np.min(arr):.2f}")
    print(f"  Max: {np.max(arr):.2f}\n")

topic_counts = Counter(all_topics)
print("Most Used Topics:")
for topic, count in topic_counts.most_common(10):
    print(f"{topic}: {count}")
print("\n")

total_emotions = sum(emotion_counter.values())
print("Emotion Distribution:")
for emotion, count in emotion_counter.items():
    percent = (count / total_emotions) * 100 if total_emotions > 0 else 0
    print(f"{emotion}: {count} ({percent:.1f}%)")
print("\n")

print_stats("Post Scores", post_scores)
print_stats("Number of Comments per Post", post_num_comments)

print_stats("Comment Scores", comment_scores)
print_stats("Comment Length (words)", comment_lengths)

print_stats("Similarity between Posts and Comments", similarities)

print("Average Toxicity Scores per Category:")
for key, values in toxicity_sums.items():
    if values:
        print(f"{key}: {np.mean(values):.4f}")
print("\n")

print("Count of Comments Detected as Toxic per Type (threshold 0.5):")
for key, count in toxicity_counts.items():
    print(f"{key}: {count}")
print("\n")

total_comments = sum(len(post.comments) for post in dataset)
toxic_comments = sum(1 for post in dataset for c in post.comments if c.is_toxic)
print(f"Percentage of toxic comments: {(toxic_comments / total_comments * 100 if total_comments > 0 else 0):.2f}%")

print("Number of posts:")
print(len(dataset))
print("Number of comments:")
print(num_of_comments)
print("Total number of words (posts + comments):")
print(total_words)
