import time

import praw
import json

CLIENT_ID = ""
CLIENT_SECRET = ""
USER_AGENT = ""

TARGET_POSTS = 5000

OUTPUT_FILE = "dataset.json"

t0 = time.time()

reddit = praw.Reddit(
    client_id=CLIENT_ID,
    client_secret=CLIENT_SECRET,
    user_agent=USER_AGENT,
    ratelimit_seconds=300
)

subreddit = reddit.subreddit("worldnews")
posts = subreddit.new(limit=TARGET_POSTS)

results = []

print(f"Fetching {TARGET_POSTS} posts from r/worldnews...\n")

for idx, post in enumerate(posts, start=1):
    post_start = time.time()
    try:
        post.comments.replace_more(limit=0)
        comments = post.comments.list()

        post_data = {
            "id": post.id,
            "title": post.title,
            "selftext": post.selftext,
            "created_utc": post.created_utc,
            "score": post.score,
            "num_comments": post.num_comments,
            "url": post.url,
            "comments": []
        }

        for c in comments:
            if hasattr(c, "body"):
                post_data["comments"].append({
                    "id": c.id,
                    "body": c.body,
                    "score": c.score,
                    "created_utc": c.created_utc,
                    "author": str(c.author)
                })

        results.append(post_data)

        post_end = time.time()
        elapsed_post = post_end - post_start
        elapsed_total = post_end - t0
        avg_time_per_post = elapsed_total / idx
        remaining_posts = TARGET_POSTS - idx
        est_remaining = remaining_posts * avg_time_per_post

        if len(results) % 50 == 0:
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"[{idx}/{TARGET_POSTS}] Post ID: {post.id} fetched in {elapsed_post:.2f}s | "
              f"Avg: {avg_time_per_post:.2f}s/post | "
              f"Est remaining: {est_remaining / 60:.2f} min")

    except Exception as e:
        print("Error on submission", post.id, e)

t1 = time.time()

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\nDone! Total time: {:.2f} seconds ({:.2f} minutes)".format(t1 - t0, (t1 - t0)/60))
print(f"Saved {len(results)} posts to {OUTPUT_FILE}")
