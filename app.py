import os
import json
import re
import streamlit as st
import dspy

from dotenv import load_dotenv
from pypdf import PdfReader


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Teaching Assistant",
    page_icon="🎓",
    layout="wide"
)


# =====================================================
# 2. LOAD API KEY
# =====================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("GROQ_API_KEY is missing. Check your .env file.")
    st.stop()


# =====================================================
# 3. CONNECT TO GROQ
# =====================================================

@st.cache_resource
def configure_dspy():

    lm = dspy.LM(
        "openai/openai/gpt-oss-20b",
        api_base="https://api.groq.com/openai/v1",
        api_key=api_key
    )

    dspy.configure(lm=lm)

    return lm


try:
    configure_dspy()

except Exception as e:
    st.error(f"Could not connect to Groq: {e}")
    st.stop()


# =====================================================
# 4. SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "lecture_text" not in st.session_state:
    st.session_state.lecture_text = ""

if "lecture_name" not in st.session_state:
    st.session_state.lecture_name = ""

if "current_quiz" not in st.session_state:
    st.session_state.current_quiz = None

if "quiz_counter" not in st.session_state:
    st.session_state.quiz_counter = 0

if "quiz_results" not in st.session_state:
    st.session_state.quiz_results = None


# =====================================================
# 5. PDF READER
# =====================================================

def extract_pdf_text(pdf_file):

    reader = PdfReader(pdf_file)

    pages_text = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text:
            pages_text.append(
                f"\n--- Page {page_number} ---\n{text}"
            )

    return "\n".join(pages_text)


# =====================================================
# 6. KNOWLEDGE BASE
# =====================================================

# This variable will contain the uploaded PDF text.

uploaded_lecture_text = ""


# =====================================================
# 7. TOOL 1: SEARCH LECTURE
# =====================================================

def search_lecture(query: str) -> str:
    """
    Search inside the uploaded lecture PDF.

    Use this tool when the student asks about
    definitions, explanations, or lecture topics.
    """

    if not uploaded_lecture_text.strip():

        return "No PDF lecture has been uploaded yet."

    print("\n[Tool Called] Search Lecture")

    # Send the lecture text to the model as context.
    # Limit the text size for this prototype.

    lecture_context = uploaded_lecture_text[:15000]

    return f"""
    Student question: {query}

    Lecture content:
    {lecture_context}

    Answer using the lecture content above.
    If the information is not available, say so.
    """


# =====================================================
# 8. TOOL 2: GRADE CALCULATOR
# =====================================================

def calculate_grade(score: float, total: float) -> str:
    """
    Calculate the student's percentage.

    score: Marks obtained by the student.
    total: Maximum possible marks.
    """

    print("\n[Tool Called] Grade Calculator")

    if total <= 0:
        return "Error: Total marks must be greater than zero."

    if score < 0:
        return "Error: Score cannot be negative."

    if score > total:
        return "Error: Score cannot be greater than total marks."

    percentage = (score / total) * 100

    return (
        f"Score: {score}/{total}\n"
        f"Percentage: {percentage:.2f}%"
    )


# =====================================================
# 9. SIGNATURE: QUIZ GENERATION
# =====================================================

class QuizGeneration(dspy.Signature):
    """
    Generate a small multiple-choice quiz using lecture content.

    Return valid JSON only.
    Do not include Markdown code fences.
    """

    lecture_text: str = dspy.InputField(
        desc="The lecture content used to create the quiz."
    )

    topic: str = dspy.InputField(
        desc="The topic of the quiz. Use 'general' for the whole lecture."
    )

    quiz_json: str = dspy.OutputField(
        desc="""
        Return valid JSON with exactly 3 questions.

        Required format:
        {
          "questions": [
            {
              "question": "Question text",
              "options": ["Option A", "Option B", "Option C", "Option D"],
              "correct_answer": "Option A",
              "explanation": "Why this answer is correct"
            }
          ]
        }

        Each question must have exactly 4 options.
        The correct_answer must exactly match one option.
        Questions must be based on the lecture content.
        """
    )


quiz_generator = dspy.Predict(QuizGeneration)


# =====================================================
# 10. TOOL 3: GENERATE QUIZ
# =====================================================

generated_quiz_data = None


def generate_quiz(topic: str) -> str:
    """
    Generate 3 multiple-choice questions from the uploaded PDF.

    Use this tool when the student asks to create
    a quiz, test, or practice questions.
    """

    global generated_quiz_data

    if not uploaded_lecture_text.strip():

        return "Cannot generate a quiz. Please upload a PDF first."

    print("\n[Tool Called] Quiz Generator")

    lecture_context = uploaded_lecture_text[:12000]

    try:

        result = quiz_generator(
            lecture_text=lecture_context,
            topic=topic
        )

        raw_json = result.quiz_json.strip()

        # Remove Markdown code fences if the model adds them.

        raw_json = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_json,
            flags=re.IGNORECASE
        ).strip()

        quiz_data = json.loads(raw_json)

        questions = quiz_data.get("questions", [])

        if len(questions) != 3:
            return "Quiz generation failed: expected exactly 3 questions."

        for question in questions:

            if (
                not isinstance(question.get("question"), str)
                or not isinstance(question.get("options"), list)
                or len(question["options"]) != 4
                or question.get("correct_answer") not in question["options"]
                or not isinstance(question.get("explanation"), str)
            ):
                return "Quiz generation failed: invalid question format."

        generated_quiz_data = quiz_data

        return (
            "Successfully generated a 3-question multiple-choice quiz "
            "from the uploaded lecture. The quiz is ready for the student."
        )

    except Exception as e:

        generated_quiz_data = None

        return f"Quiz generation error: {str(e)}"


# =====================================================
# 11. DSPy SIGNATURE: STUDENT ASSISTANT
# =====================================================

class StudentAssistant(dspy.Signature):
    """
    You are an educational AI assistant.

    Choose the appropriate tool for the student's request.

    Rules:
    1. Use search_lecture for questions about lecture content.
    2. Use calculate_grade for grade calculations.
    3. Use generate_quiz when the student requests a quiz.
    4. Do not invent information from the lecture.
    5. Explain answers clearly and simply.
    6. If no PDF is uploaded, tell the student.
    """

    question: str = dspy.InputField(
        desc="The student's question."
    )

    answer: str = dspy.OutputField(
        desc="A helpful answer for the student."
    )


# =====================================================
# 12. CREATE REACT AGENT
# =====================================================

@st.cache_resource
def create_agent():

    return dspy.ReAct(
        StudentAssistant,
        tools=[
            search_lecture,
            calculate_grade,
            generate_quiz
        ],
        max_iters=4
    )


agent = create_agent()


# =====================================================
# 13. SIDEBAR AND PDF UPLOAD
# =====================================================

st.sidebar.title("🎓 AI Teaching Assistant")

st.sidebar.subheader("Upload Your Lecture")

uploaded_file = st.sidebar.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

if uploaded_file is not None:

    if uploaded_file.name != st.session_state.lecture_name:

        try:

            extracted_text = extract_pdf_text(uploaded_file)

            if not extracted_text.strip():

                st.sidebar.error(
                    "No selectable text found. This PDF may need OCR."
                )

            else:

                st.session_state.lecture_text = extracted_text

                st.session_state.lecture_name = uploaded_file.name

                st.session_state.current_quiz = None

                st.session_state.quiz_results = None

                st.sidebar.success("PDF uploaded successfully!")

        except Exception as e:

            st.sidebar.error(f"PDF reading error: {e}")


if st.session_state.lecture_text:

    st.sidebar.info(
        f"📄 Current lecture: {st.session_state.lecture_name}"
    )

    st.sidebar.caption(
        f"Extracted characters: {len(st.session_state.lecture_text):,}"
    )

else:

    st.sidebar.warning("Upload a PDF to start.")


# Make the uploaded content available to the tools.

uploaded_lecture_text = st.session_state.lecture_text


st.sidebar.divider()

st.sidebar.subheader("Available Tools")

st.sidebar.write("📚 Search Lecture")
st.sidebar.write("🧮 Grade Calculator")
st.sidebar.write("📝 Quiz Generator")

st.sidebar.divider()

if st.sidebar.button("Clear Chat", use_container_width=True):

    st.session_state.messages = []

    st.session_state.current_quiz = None

    st.session_state.quiz_results = None

    st.rerun()


# =====================================================
# 14. MAIN PAGE
# =====================================================

st.title("🎓 AI Teaching Assistant")

st.caption(
    "DSPy + ReAct + Groq | Learn, Ask, Practice"
)

st.write(
    "Upload your lecture, ask questions, "
    "calculate your grade, or generate a quiz."
)


# =====================================================
# 15. DISPLAY CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            trajectory = message.get("trajectory", {})

            if trajectory:

                with st.expander("🔍 Agent Execution Trace"):

                    for key, value in trajectory.items():

                        st.markdown(f"**{key}**")

                        st.code(str(value))


# =====================================================
# 16. CHAT INPUT
# =====================================================

question = st.chat_input(
    "Ask about your lecture, calculate a grade, or request a quiz..."
)


# =====================================================
# 17. RUN THE REACT AGENT
# =====================================================

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Agent is thinking..."):

            try:

                # Reset the latest generated quiz.

                generated_quiz_data = None

                # Detect quiz requests and call the quiz tool directly.
                # ReAct is still used for lecture questions and grade calculations.

                quiz_keywords = [
                    "quiz",
                    "test",
                    "questions",
                    "practice",
                    "كويز",
                    "اختبار",
                    "اسئلة",
                    "أسئلة"
                ]

                is_quiz_request = any(
                    word in question.lower()
                    for word in quiz_keywords
                )

                if is_quiz_request and st.session_state.lecture_text.strip():

                    tool_result = generate_quiz("general")

                    answer = tool_result

                    trajectory = {
                        "tool": "generate_quiz",
                        "topic": "general",
                        "result": tool_result
                    }

                else:

                    # Use ReAct for all other requests.
                    result = agent(question=question)

                    answer = result.answer

                    trajectory = result.trajectory

                st.markdown(answer)

                # Save generated quiz if the Quiz Tool was called.

                if generated_quiz_data is not None:

                    st.session_state.quiz_counter += 1

                    st.session_state.current_quiz = (
                        generated_quiz_data
                    )

                    st.session_state.quiz_results = None

                # Show execution trace.

                with st.expander("🔍 Agent Execution Trace"):

                    for key, value in trajectory.items():

                        st.markdown(f"**{key}**")

                        st.code(str(value))

                # Save assistant response.

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "trajectory": trajectory

                })

            except Exception as e:

                st.error(f"Agent error: {e}")


# =====================================================
# 18. INTERACTIVE QUIZ
# =====================================================

if st.session_state.current_quiz:

    st.divider()

    st.header("📝 Your Lecture Quiz")

    st.write(
        "Choose one answer for each question, then submit."
    )

    questions = st.session_state.current_quiz["questions"]

    quiz_number = st.session_state.quiz_counter

    with st.form(f"quiz_form_{quiz_number}"):

        selected_answers = []

        for i, item in enumerate(questions):

            st.subheader(f"Question {i + 1}")

            st.write(item["question"])

            selected = st.radio(
                "Choose your answer:",
                item["options"],
                key=f"quiz_{quiz_number}_{i}"
            )

            selected_answers.append(selected)

            st.divider()

        submitted = st.form_submit_button(
            "Submit My Answers",
            use_container_width=True
        )

    if submitted:

        correct_count = 0

        feedback = []

        for i, item in enumerate(questions):

            correct_answer = item["correct_answer"]

            student_answer = selected_answers[i]

            is_correct = student_answer == correct_answer

            if is_correct:
                correct_count += 1

            feedback.append({

                "question": item["question"],

                "student_answer": student_answer,

                "correct_answer": correct_answer,

                "is_correct": is_correct,

                "explanation": item["explanation"]

            })

        percentage = (
            correct_count / len(questions)
        ) * 100

        st.session_state.quiz_results = {

            "correct": correct_count,

            "total": len(questions),

            "percentage": percentage,

            "feedback": feedback

        }


# =====================================================
# 19. DISPLAY QUIZ RESULTS
# =====================================================

if st.session_state.quiz_results:

    results = st.session_state.quiz_results

    st.divider()

    st.subheader("📊 Your Quiz Results")

    st.metric(
        "Your Score",
        f"{results['correct']} / {results['total']}"
    )

    st.progress(
        results["percentage"] / 100
    )

    st.write(
        f"Percentage: {results['percentage']:.2f}%"
    )

    for i, item in enumerate(results["feedback"]):

        if item["is_correct"]:

            st.success(f"Question {i + 1}: Correct!")

        else:

            st.error(f"Question {i + 1}: Incorrect")

        st.write(
            f"Your answer: {item['student_answer']}"
        )

        st.write(
            f"Correct answer: {item['correct_answer']}"
        )

        st.info(
            f"Explanation: {item['explanation']}"
        )