
import streamlit as st
import easyocr
import numpy as np
import cv2
import re
from PIL import Image
from spellchecker import SpellChecker


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Homework Checker",
    page_icon="✍️",
    layout="wide"
)


# ---------------- WEBSITE HEADER ----------------

st.title("✍️ AI Homework Checker")

st.write(
    "Smart spelling and handwriting feedback for students."
)

st.info(
    "Upload your handwritten English homework. "
    "The tool checks possible spelling mistakes and visible "
    "handwriting patterns. It does not check grammar."
)


# ---------------- EASY OCR READER ----------------

@st.cache_resource
def load_reader():
    return easyocr.Reader(["en"], gpu=False)


# ---------------- SPELLING CHECKER ----------------

def check_spelling(text):

    spell = SpellChecker()

    words = re.findall(r"[A-Za-z']+", text)

    errors = []

    for word in words:

        if len(word) > 1 and word.lower() not in spell:

            correction = spell.correction(word.lower())

            errors.append({
                "Original": word,
                "Suggested": correction or "No suggestion"
            })

    return words, errors


# ---------------- HANDWRITING ANALYSIS ----------------

def analyze_handwriting(image):

    img = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    blur = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    _, binary = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    height, width = binary.shape

    ink_ratio = (
        np.count_nonzero(binary) / binary.size
    )

    # ---------------- DETECT WRITING LINES ----------------

    row_count = np.count_nonzero(
        binary,
        axis=1
    )

    active_rows = np.where(
        row_count > max(2, int(width * 0.008))
    )[0]

    line_count = 0

    if len(active_rows):

        groups = np.split(
            active_rows,
            np.where(np.diff(active_rows) > 5)[0] + 1
        )

        line_count = sum(
            1 for group in groups
            if len(group) >= 3
        )

    # ---------------- LETTER SIZE CONSISTENCY ----------------

    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            binary,
            8
        )
    )

    sizes = stats[1:, cv2.CC_STAT_HEIGHT]

    areas = stats[1:, cv2.CC_STAT_AREA]

    valid = (
        (areas >= 5) &
        (areas < height * width * 0.02)
    )

    valid_sizes = sizes[valid]

    size_score = None

    if len(valid_sizes) >= 5:

        variation = (
            np.std(valid_sizes) /
            max(np.mean(valid_sizes), 1)
        )

        size_score = max(
            0,
            min(100, 100 - variation * 100)
        )

    # ---------------- STROKE SLANT ANALYSIS ----------------

    edges = cv2.Canny(
        binary,
        50,
        150
    )

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=20,
        minLineLength=max(8, int(height * 0.025)),
        maxLineGap=4
    )

    angles = []

    # FIXED: Handle both 2D and 3D HoughLinesP arrays

    if lines is not None:

        lines = np.asarray(lines).reshape(-1, 4)

        for line in lines:

            x1, y1, x2, y2 = line

            dx = x2 - x1

            dy = y2 - y1

            if abs(dx) > 2 and abs(dy) > 1:

                angle = np.degrees(
                    np.arctan2(dy, dx)
                )

                if -75 < angle < 75:

                    angles.append(angle)

    slant_score = None

    if len(angles) >= 5:

        slant_score = max(
            0,
            min(100, 100 - np.std(angles) * 2.5)
        )

    return {

        "lines": line_count,

        "ink": ink_ratio,

        "size": size_score,

        "slant": slant_score

    }


# ---------------- HANDWRITING FEEDBACK ----------------

def handwriting_feedback(result, style):

    feedback = []

    if result["lines"] > 0:

        feedback.append(
            f"Approximately {result['lines']} writing lines detected."
        )

    else:

        feedback.append(
            "Writing lines could not be identified clearly."
        )

    # Letter size feedback

    if result["size"] is not None:

        feedback.append(
            f"Letter/component size consistency estimate: "
            f"{result['size']:.0f}/100."
        )

        if result["size"] >= 75:

            feedback.append(
                "Good letter size consistency."
            )

        else:

            feedback.append(
                "Try maintaining a more consistent letter size."
            )

    else:

        feedback.append(
            "Not enough separated characters to estimate size consistency."
        )

    # Slant feedback

    if result["slant"] is not None:

        feedback.append(
            f"Stroke/slant consistency estimate: "
            f"{result['slant']:.0f}/100."
        )

        if result["slant"] >= 75:

            feedback.append(
                "Your detected stroke directions appear fairly consistent."
            )

        else:

            feedback.append(
                "Try maintaining consistent letter slant."
            )

    else:

        feedback.append(
            "Slant could not be measured confidently."
        )

    # Writing density

    if result["ink"] < 0.002:

        feedback.append(
            "Very little writing detected."
        )

    elif result["ink"] > 0.20:

        feedback.append(
            "The page looks very dense. Check spacing and image quality."
        )

    else:

        feedback.append(
            "Visible writing density is within a usable range."
        )

    # Print handwriting feedback

    if style == "Print":

        feedback.extend([
            "Keep individual letters clearly separated.",
            "Maintain similar letter height.",
            "Keep letters sitting on the writing line.",
            "Avoid overlapping letters.",
            "Maintain equal spacing between words."
        ])

    # Cursive handwriting feedback

    elif style == "Cursive":

        feedback.extend([
            "Keep connections between letters clear.",
            "Maintain consistent word spacing.",
            "Avoid overlapping connected strokes.",
            "Maintain a consistent writing slant.",
            "Keep letter connections smooth and readable."
        ])

    # Mixed handwriting feedback

    else:

        feedback.extend([
            "Maintain consistent letter size.",
            "Keep word spacing clear.",
            "Ensure letters are readable whether joined or separate.",
            "Maintain proper alignment.",
            "Avoid unnecessary overlapping strokes."
        ])

    return feedback


# ---------------- SIDEBAR SETTINGS ----------------

st.sidebar.title("Settings")

style = st.sidebar.selectbox(
    "Handwriting style",
    [
        "Print",
        "Cursive",
        "Mixed / Not sure"
    ]
)

st.sidebar.write("English language")

st.sidebar.write(
    "Grammar checking: Disabled"
)


# ---------------- UPLOAD HOMEWORK ----------------

st.header("Upload Homework")

uploaded_file = st.file_uploader(
    "Choose a handwritten homework image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)

st.caption(
    "Use a clear photograph taken from above with good lighting."
)


# ---------------- PROCESS HOMEWORK ----------------

if uploaded_file:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            image,
            caption="Your uploaded homework",
            use_container_width=True
        )

        if st.button(
            "Check My Homework",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Analyzing handwriting and checking spelling..."
            ):

                # OCR

                reader = load_reader()

                results = reader.readtext(
                    np.array(image),
                    detail=1,
                    paragraph=False
                )

                recognized_text = " ".join(
                    item[1]
                    for item in results
                )

                confidence = (
                    np.mean([
                        item[2]
                        for item in results
                    ])
                    if results else None
                )

                # Spelling

                words, errors = check_spelling(
                    recognized_text
                )

                # Handwriting

                handwriting = analyze_handwriting(
                    image
                )

                feedback = handwriting_feedback(
                    handwriting,
                    style
                )

            # ---------------- REPORT ----------------

            st.divider()

            st.header("Your Homework Report")

            tab1, tab2 = st.tabs([
                "📝 Spelling Report",
                "✍️ Handwriting Report"
            ])

            # ---------------- SPELLING REPORT ----------------

            with tab1:

                st.subheader("Recognized Text")

                st.text_area(
                    "Detected homework text",
                    recognized_text,
                    height=150
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Words detected",
                    len(words)
                )

                c2.metric(
                    "Possible spelling errors",
                    len(errors)
                )

                c3.metric(
                    "OCR confidence",
                    f"{confidence * 100:.0f}%"
                    if confidence is not None
                    else "N/A"
                )

                if errors:

                    st.subheader(
                        "Spelling Corrections"
                    )

                    st.dataframe(
                        errors,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.success(
                        "No possible spelling errors detected."
                    )

                st.caption(
                    "OCR can misread handwriting. Verify the recognized "
                    "text and suggested corrections."
                )

            # ---------------- HANDWRITING REPORT ----------------

            with tab2:

                st.subheader(
                    f"{style} Handwriting Analysis"
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Writing lines",
                    handwriting["lines"]
                    if handwriting["lines"]
                    else "Unclear"
                )

                c2.metric(
                    "Size consistency",
                    f"{handwriting['size']:.0f}/100"
                    if handwriting["size"] is not None
                    else "Not available"
                )

                c3.metric(
                    "Slant consistency",
                    f"{handwriting['slant']:.0f}/100"
                    if handwriting["slant"] is not None
                    else "Not available"
                )

                st.subheader(
                    "Detailed Feedback"
                )

                for item in feedback:

                    st.write(
                        "• " + item
                    )

                st.warning(
                    "These are basic visual estimates, not a validated "
                    "handwriting-quality score. Individual letter formation "
                    "and print-versus-cursive classification are not "
                    "verified by this version."
                )

            # ---------------- DOWNLOAD REPORT ----------------

            report = [

                "AI HOMEWORK CHECKER REPORT",

                "",

                "Recognized Text:",

                recognized_text,

                "",

                "Possible Spelling Errors:",

                *[
                    f"{e['Original']} -> {e['Suggested']}"
                    for e in errors
                ],

                "",

                "Handwriting Feedback:",

                *feedback,

                "",

                "Please review automated suggestions with a teacher."

            ]

            st.download_button(
                "Download Homework Report",
                "\n".join(report),
                file_name="homework_report.txt",
                mime="text/plain"
            )

    except Exception as error:

        st.error(
            "Unable to process this image."
        )

        st.exception(error)


# ---------------- HOME INSTRUCTIONS ----------------

else:

    st.markdown("""
    ### How to use

    1. Upload your handwritten homework.
    2. Select print or cursive handwriting.
    3. Click Check My Homework.
    4. View spelling mistakes.
    5. Read handwriting feedback.
    6. Download your report.
    """)

