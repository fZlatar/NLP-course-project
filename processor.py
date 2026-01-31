from domain import CleaningStage, Pipeline, QualityStage, TopicsStage, EmotionStage, ToxicityStage
from loader import load_dataset, save_dataset

def main() -> None:
    dataset = load_dataset("dataset.json")

    pipeline = Pipeline()
    pipeline.add_stage(CleaningStage())
    pipeline.add_stage(QualityStage())
    pipeline.add_stage(TopicsStage())
    pipeline.add_stage(EmotionStage())
    pipeline.add_stage(ToxicityStage())

    processed_dataset = pipeline.run(dataset)

    save_dataset("processed_dataset.json", processed_dataset)


if __name__ == "__main__":
    main()