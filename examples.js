const benchmarkTasks = [
  {
    "id": "description",
    "title": "Target description",
    "count": 10559,
    "testCount": 861,
    "kind": "Open-ended",
    "example": {
      "question": "Describe the target in the red box. Include its start and end positions, direction, path shape, and frame-to-frame displacement.",
      "options": [],
      "answer": "The train travels up and to the left, from the lower-right to the upper-left of the image, along a gently curved path. Its frame-to-frame displacement varies moderately.",
      "video": "assets/sequences/ootb_train_6_obj1.mp4",
      "poster": "assets/sequences/ootb_train_6_obj1.webp"
    }
  },
  {
    "id": "future",
    "title": "Future motion prediction",
    "count": 10559,
    "testCount": 861,
    "kind": "Open-ended",
    "example": {
      "question": "Based on the opening segment, how is the aircraft in the red box likely to move next?",
      "options": [],
      "answer": "The aircraft is expected to continue mainly to the left with a slight upward drift, following a largely straight path toward the lower-left of the image. Its frame-to-frame displacement is likely to decrease later in the sequence.",
      "video": "assets/sequences/satmtb_airplane_29_obj1_prefix30.mp4",
      "poster": "assets/sequences/satmtb_airplane_29_obj1.webp"
    }
  },
  {
    "id": "position",
    "title": "Start–end position QA",
    "count": 7850,
    "testCount": 861,
    "kind": "Multiple choice",
    "example": {
      "question": "Divide the image into a 3×3 grid. In which cells does the center of the car’s red box start and end?",
      "options": [
        "The car starts in the bottom-left cell and ends in the center cell.",
        "The car starts in the bottom-left cell and ends in the middle-right cell.",
        "The car starts in the middle-left cell and ends in the middle-right cell.",
        "The car starts in the bottom-left cell and ends in the top-right cell."
      ],
      "answer": "B. The car starts in the bottom-left cell and ends in the middle-right cell.",
      "video": "assets/sequences/ootb_car_1_obj1.mp4",
      "poster": "assets/sequences/ootb_car_1_obj1.webp"
    }
  },
  {
    "id": "direction",
    "title": "Motion direction QA",
    "count": 10559,
    "testCount": 861,
    "kind": "Multiple choice",
    "example": {
      "question": "What is the vessel’s overall direction of motion in the image?",
      "options": [
        "Mostly downward, with a smaller rightward component.",
        "Mostly downward, with a smaller leftward component.",
        "Mostly rightward, with little vertical movement.",
        "Mostly upward, with a smaller rightward component."
      ],
      "answer": "A. Mostly downward, with a smaller rightward component.",
      "video": "assets/sequences/satmtb_ship_24_obj1.mp4",
      "poster": "assets/sequences/satmtb_ship_24_obj1.webp"
    }
  },
  {
    "id": "attribute",
    "title": "Trajectory attribute QA",
    "count": 9298,
    "testCount": 880,
    "kind": "Multiple choice",
    "example": {
      "question": "How far does the aircraft in the red box move overall, and how much does its displacement vary from frame to frame?",
      "options": [
        "It moves across the image along a straight path, with consistent frame-to-frame displacement.",
        "It stays nearly stationary, with small, consistent shifts between frames.",
        "It stays near its starting position, with erratic shifts between frames.",
        "It moves across the image along a straight path, with widely varying frame-to-frame displacement."
      ],
      "answer": "B. It stays nearly stationary, with small, consistent shifts between frames.",
      "video": "assets/sequences/satmtb_airplane_32_obj6.mp4",
      "poster": "assets/sequences/satmtb_airplane_32_obj6.webp"
    }
  }
];
