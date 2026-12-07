
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma4"


def generate_booking_explanation( booking_details,cancellation_probability,prediction):
    """
    Generate an explanation of the Random Forest prediction
    using the local Gemma 4 model.
    """

    probability_percent = cancellation_probability * 100

    prompt = f"""
You are a hotel booking management assistant.

A Random Forest machine learning model has analyzed a hotel reservation.

BOOKING DETAILS:
{booking_details}

MACHINE LEARNING RESULT:
Predicted cancellation: {prediction}
Cancellation probability: {probability_percent:.2f}%

YOUR TASK:
1. Explain the prediction in simple language.
2. Identify relevant booking details that may help interpret the risk.
3. Suggest three practical actions the hotel management could consider.

IMPORTANT RULES:
- The Random Forest model is responsible for the prediction.
- Do not change or recalculate its probability.
- Do not claim that any feature caused the cancellation risk.
- Do not invent hotel policies or claim that an action guarantees success.
- Clearly distinguish model predictions from practical suggestions.
- If the probability is low, do not describe the booking as high risk.
- Keep your response concise and professional.
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 600
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result.get(
            "response",
            "The AI assistant returned an empty response."
        )

    except requests.exceptions.RequestException as error:
        return f"Unable to connect to the AI assistant: {error}"



# Assistant Chatbot 


def chat_with_gemma(messages, booking_context=None):
    """
    Send conversation history and optional booking prediction
    context to the local Gemma 4 model.
    """

    system_prompt = """
You are a helpful AI assistant for hotel booking management.
You are created or designed or developed  by Prateek Bhandari .
Your name is Hotel Intelligence AI.

Your responsibilities:
1. Answer questions about hotel bookings and cancellations.
2. Explain machine learning predictions in simple language.
3. Suggest practical actions for hotel management.
4. Explain booking-related concepts when asked.

Important rules:
- Be professional, clear, and concise.
- Do not invent hotel policies or business information.
- Do not claim that a booking will definitely be cancelled.
- Treat machine learning probabilities as estimates, not guarantees.
- Do not change or recalculate the Random Forest prediction.
- Do not claim that a feature caused a cancellation.
- If information is unavailable, clearly say so.
"""

    if booking_context:
        system_prompt += f"""

LATEST BOOKING PREDICTION CONTEXT:
{booking_context}

You may use this information when answering questions
about the latest booking prediction.
"""

    chat_messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    chat_messages.extend(messages)

    payload = {
        "model": "gemma4",
        "messages": chat_messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.3,
            "num_predict": 600
        }
    }

    try:
        response = requests.post(
            "http://localhost:11434/api/chat",
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        return result.get("message", {}).get(
            "content",
            "The AI assistant returned an empty response."
        )

    except requests.exceptions.RequestException as error:
        return f"Unable to connect to Gemma 4: {error}"
