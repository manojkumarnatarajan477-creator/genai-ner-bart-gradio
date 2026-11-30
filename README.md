## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework
### NAME: MANOJ KUMAR N
### REGISTER NUMBER: 212225230168

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
To develop an interactive application that automatically identifies and classifies named entities such as persons, organizations, locations, and miscellaneous entities from unstructured text. The application uses a fine-tuned BERT model from Hugging Face Transformers and provides the results through a user-friendly Gradio web interface.


### DESIGN STEPS:

#### STEP 1:
Install the required Python libraries such as Transformers, PyTorch, and Gradio. Import the necessary modules and load the pre-trained dslim/bert-base-NER model using the Transformers pipeline.


#### STEP 2:
Develop a Python function to accept user input, process the text using the NER model, and extract named entities along with their categories and confidence scores.


#### STEP 3:
Create an interactive web interface using Gradio with a text input box and a structured output table. Launch the application to identify and display the recognized entities.


### PROGRAM:
```py
!pip install transformers torch gradio

from transformers import pipeline
import gradio as gr

ner_pipeline = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)


def ner(input_text):
    output = ner_pipeline(input_text)

    entities = []

    for item in output:
        entities.append({
            "entity": item["entity_group"],
            "start": item["start"],
            "end": item["end"]
        })

    return {
        "text": input_text,
        "entities": entities
    }


demo = gr.Interface(
    fn=ner,
    inputs=gr.Textbox(
        label="Enter Text",
        lines=3,
        placeholder="Enter your sentence here..."
    ),
    outputs=gr.JSON(label="Detected Entities"),
    title="Named Entity Recognition App",
    description="Identify Persons, Organizations, Locations and other entities using BERT.",
    examples=[
        ["My name is Andrew and I live in California."],
        ["Google was founded by Larry Page and Sergey Brin."],
        ["Virat Kohli plays cricket for India."],
       
    ]
)

# Launch application
demo.launch(share=True)

```




### OUTPUT:
<img width="973" height="892" alt="Screenshot 2026-11-30 185757" src="https://github.com/user-attachments/assets/835ecdfe-394b-4467-91d6-467eb5578bce" />

```
```


<img width="1917" height="956" alt="Screenshot 2026-11-30 185500" src="https://github.com/user-attachments/assets/d8cca188-0bf6-4289-9486-9845959cf79b" />



### RESULT:
Thus, the Named Entity Recognition (NER) prototype was successfully designed and developed using the fine-tuned BERT model and Gradio framework. The application identifies and classifies named entities such as persons, organizations, locations, and miscellaneous entities from user-provided text and displays the results through an interactive web interface.
