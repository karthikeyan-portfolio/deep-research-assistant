Deep Research Assistant

An AI-powered, multi-agent deep research assistant built with LangGraph, LangChain, FastAPI, and Tavily. It conducts structured research through multiple AI-generated analyst personas, performs iterative web searches, gathers expert perspectives, and synthesizes the findings into a comprehensive Markdown research report.

The application incorporates a human-in-the-loop review process, allowing users to review and refine the proposed analyst team before research begins.

Table of Contents
Overview
Key Features
Architecture
Research Workflow
Technology Stack
Project Structure
Prerequisites
Installation
Configuration
Running the Application
API Reference
End-to-End Usage Example
How It Works
Error Handling
Limitations and Considerations
Future Improvements
Conclusion
Overview

Traditional AI research workflows often rely on a single model generating answers from a limited context. This project takes a different approach by simulating a collaborative research team.

Given a research topic, the system:

Generates a team of AI research analysts with distinct expertise and perspectives.
Pauses execution for human review and approval.
Conducts independent research interviews with each analyst.
Generates targeted search queries based on the ongoing conversations.
Retrieves relevant web content using Tavily.
Uses retrieved information to formulate evidence-informed analyst responses.
Produces individual research sections from each interview.
Synthesizes the sections into a comprehensive report.
Generates an introduction and conclusion.
Deduplicates and consolidates source references.
Saves the final report as a Markdown file.

The workflow is orchestrated using LangGraph, enabling stateful execution, conditional routing, parallel processing, and checkpoint-based human interaction.

Key Features
1. Multi-Agent Research

Dynamically generates multiple research analysts based on the given topic.

Each analyst has:

A unique name.
An organizational affiliation.
A specialized professional role.
A description defining their research perspective.

The system validates that analyst names and roles are unique.

2. Human-in-the-Loop Review

Research does not begin immediately after analyst generation.

Instead, the workflow pauses and allows the user to:

Review the generated analyst team.
Approve the proposed team.
Provide feedback to regenerate the analysts.

This ensures that the research team aligns with the user's expectations before significant research execution begins.

3. Iterative Web Research

Each analyst conducts an interactive research interview.

The research cycle includes:

Generating a relevant research question.
Creating a search query from the conversation.
Retrieving relevant documents from Tavily.
Extracting page content.
Generating an expert response grounded in retrieved context.
Repeating the process until the interview reaches its configured turn limit or the analyst determines that the interview is complete.
4. Parallel Analyst Interviews

Once the analyst team is approved, LangGraph uses its Send API to dispatch independent interview workflows.

Each analyst performs research independently, allowing the system to explore multiple dimensions of the same topic concurrently.

5. Research Report Synthesis

The collected analyst interviews are transformed into individual research sections.

The system then generates:

A comprehensive research body.
An introduction.
A conclusion.
A consolidated sources section.

These components are assembled into a single Markdown document.

6. Source Attribution

The retrieval pipeline:

Validates search results using Pydantic.
Removes duplicate URLs.
Skips invalid or empty documents.
Sorts documents by relevance score.
Limits the amount of extracted page content.

The final report includes a deduplicated list of source URLs.

7. Persistent Workflow Checkpoints

The research graph supports LangGraph checkpointing.

The FastAPI application uses MemorySaver to maintain graph state across API requests during the application's lifetime.

This enables the application to pause for analyst approval and resume execution later.

8. Markdown Report Export

Completed research reports are saved as Markdown files.

Report filenames contain a sanitized version of the research topic and a timestamp.

Example:

text
artifacts/
└── artificial_intelligence_2026-11-15_17-30-00.md

The generated report can also be retrieved directly through the REST API.

Architecture

The application consists of three major layers:

API Layer: Exposes REST endpoints for starting research, reviewing analysts, tracking execution, and retrieving reports.
Orchestration Layer: Uses LangGraph to manage the overall research workflow and individual analyst interviews.
Research Layer: Uses an LLM and Tavily to generate research questions, retrieve information, formulate answers, and synthesize findings.
High-Level Architecture
mermaid
flowchart TD
    A[User] --> B[FastAPI]
    B --> C[Research Graph]

    C --> D[Generate Analysts]
    D --> E[Human Review]

    E -->|Feedback| D
    E -->|Approval| F[Parallel Analyst Interviews]

    F --> G[Analyst 1]
    F --> H[Analyst 2]
    F --> I[Analyst N]

    G --> J[Research Synthesis]
    H --> J
    I --> J

    J --> K[Generate Introduction]
    J --> L[Generate Report Body]
    J --> M[Generate Conclusion]

    K --> N[Finalize Report]
    L --> N
    M --> N

    N --> O[Save Markdown Report]
    O --> P[Retrieve Report through API]

Core Components
Component	Responsibility
schema.py	Defines Pydantic models and LangGraph state schemas.
retrieval.py	Integrates with Tavily and retrieves validated source documents.
nodes.py	Implements the research nodes, analyst interviews, and report generation logic.
interview_graph.py	Defines the individual analyst interview workflow.
research_graph.py	Defines the complete multi-agent research workflow.
api.py	Exposes the research workflow through FastAPI endpoints.
config.py	Manages application configuration and environment variables.
llm.py	Configures the language model.
prompts.py	Contains prompts for analyst generation, interviews, search, and report synthesis.
Research Workflow

The application uses two interconnected LangGraph workflows.

1. Main Research Graph

The main graph coordinates the entire research process.

mermaid
flowchart TD
    START --> A[Create Analysts]
    A --> B[Human Feedback]
    B -->|Not Approved| C[Regenerate Analysts]
    C --> B
    B -->|Approved| D[Conduct Analyst Interviews]

    D --> E[Write Report Body]
    D --> F[Write Introduction]
    D --> G[Write Conclusion]

    E --> H[Finalize Report]
    F --> H
    G --> H

    H --> I[Save Report]
    I --> END


The graph uses an interrupt before the human_feedback node.

This creates a checkpoint where the application can inspect the generated analysts and wait for user input.

2. Analyst Interview Graph

Each analyst executes an independent interview workflow.

mermaid
flowchart TD
    START --> A[Generate Research Question]
    A --> B{Interview Complete?}

    B -->|Yes| C[Save Interview]
    B -->|No| D[Generate Search Query]

    D --> E[Search Tavily]
    E --> F[Generate Expert Answer]

    F --> G{Maximum Turns Reached?}

    G -->|No| A
    G -->|Yes| C

    C --> H[Write Research Section]
    H --> END


The interview process is iterative.

For each research question, the analyst generates a targeted search query, retrieves relevant web documents, and formulates an answer using the retrieved context and conversation history.

The interview terminates when either:

The analyst marks the interview as complete.
The configured maximum number of expert responses is reached.
Technology Stack
Technology	Purpose
Python	Primary programming language
LangGraph	Stateful agent orchestration and workflow management
LangChain	LLM integration and message management
Pydantic	Data validation and structured LLM outputs
FastAPI	REST API framework
Tavily	Web search and content retrieval
Requests	HTTP communication with Tavily
Uvicorn	ASGI application server
MemorySaver	In-memory LangGraph checkpointing
Core Concepts Used
StateGraph: Defines stateful workflows.
Conditional Edges: Implements dynamic workflow routing.
Send API: Dispatches parallel analyst interviews.
Structured Output: Ensures predictable LLM-generated data structures.
Checkpointing: Supports pausing and resuming workflows.
Human-in-the-Loop: Introduces user approval before research execution.
Project Structure

A suggested project structure based on the implemented modules:

text
deep-research-assistant/
│
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── schema.py
│   ├── nodes.py
│   ├── retrieval.py
│   ├── interview_graph.py
│   ├── research_graph.py
│   ├── config.py
│   ├── llm.py
│   └── prompts.py
│
├── artifacts/
│   └── .gitkeep
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md

Prerequisites

Before running the application, ensure that you have:

Python 3.10 or later (Python 3.11+ recommended).
A Tavily API key.
Access to a supported LLM provider.
The corresponding model API credentials.
Installation
1. Clone the Repository
bash
git clone <repository-url>
cd deep-research-assistant

2. Create a Virtual Environment
bash
python -m venv .venv


Activate the environment.

Linux / macOS

bash
source .venv/bin/activate


Windows

bash
.venv\Scripts\activate

3. Install Dependencies

If a requirements.txt file is available:

bash
pip install -r requirements.txt


Otherwise, install the required packages according to your LLM provider and configuration:

bash
pip install fastapi uvicorn langgraph langchain langchain-core pydantic requests


Also install the appropriate LangChain integration package for your chosen LLM provider.

Configuration

Create a .env file in the project root.

The exact environment variable names depend on the implementation of config.py and llm.py.

A typical configuration could look like:

env
# LLM Configuration
LLM_MODEL=your-model-name
LLM_API_KEY=your-llm-api-key

# Tavily Configuration
TAVILY_API_KEY=your-tavily-api-key

# Research Configuration
MAX_ANALYSTS=3
MAX_INTERVIEW_TURNS=3
MAX_SEARCH_RESULTS=5
MAX_PAGE_CONTENT=10000

# Report Configuration
ARTIFACTS_DIR=artifacts


Important: The variables above are illustrative. Ensure that their names and types match the actual settings defined in app/config.py and the model initialization in app/llm.py.

Configuration Parameters
Parameter	Description
TAVILY_API_KEY	API key used for web research.
MAX_ANALYSTS	Default number of research analysts.
MAX_INTERVIEW_TURNS	Maximum number of expert responses per interview.
MAX_SEARCH_RESULTS	Maximum search results retrieved per query.
MAX_PAGE_CONTENT	Maximum extracted content length per source document.
ARTIFACTS_DIR	Directory used to store generated reports.
LLM configuration	Provider-specific model and authentication settings.
Running the Application

Start the FastAPI server using Uvicorn:

bash
uvicorn app.api:app --reload


The application will be available at:

text
http://localhost:8000

API Documentation

FastAPI automatically provides interactive API documentation.

Swagger UI: http://localhost:8000/docs
ReDoc: http://localhost:8000/redoc
Health Check
bash
curl http://localhost:8000/health


Expected response:

json
{
  "status": "ok"
}

API Reference

The application exposes the following endpoints.

Method	Endpoint	Description
GET	/health	Checks application health.
POST	/research	Starts a new research workflow.
POST	/research/{thread_id}/feedback	Approves analysts or submits feedback.
GET	/research/{thread_id}	Retrieves research execution status.
GET	/research/{thread_id}/report	Retrieves the completed report.
1. Start Research

Endpoint

http
POST /research


Request Body

json
{
  "topic": "The impact of artificial intelligence on healthcare",
  "max_analysts": 3
}


The endpoint generates the analyst team and pauses the workflow for human review.

Example Response

json
{
  "thread_id": "a1b2c3d4e5f67890",
  "topic": "The impact of artificial intelligence on healthcare",
  "status": "awaiting_review",
  "analysts": [
    {
      "name": "Dr. Alex Morgan",
      "affiliation": "Healthcare Research Institute",
      "role": "Healthcare AI Researcher",
      "description": "Focuses on clinical applications of artificial intelligence."
    }
  ],
  "artifact_path": null,
  "error": null
}


The analyst details above are illustrative.

Save the returned thread_id for subsequent requests.

2. Submit Analyst Feedback

Endpoint

http
POST /research/{thread_id}/feedback


There are two possible operations.

Option A: Approve the analyst team

json
{
  "approved": true,
  "feedback": ""
}


This resumes the research workflow and starts the analyst interviews in the background.

Option B: Request analyst modifications

json
{
  "approved": false,
  "feedback": "Include an expert specializing in healthcare data privacy and regulatory compliance."
}


The system regenerates the analyst team using the provided feedback and pauses again for review.

Repeat this process until the analyst team is approved.

3. Check Research Status

Endpoint

http
GET /research/{thread_id}


This endpoint returns the current state of the research workflow.

Possible statuses:

Status	Description
awaiting_review	Waiting for analyst approval or feedback.
running	Analyst interviews and report generation are in progress.
completed	Research and report generation are complete.
failed	An error occurred during research execution.

Example Response

json
{
  "thread_id": "a1b2c3d4e5f67890",
  "topic": "The impact of artificial intelligence on healthcare",
  "status": "running",
  "analysts": [],
  "artifact_path": null,
  "error": null
}


Poll this endpoint periodically until the status becomes completed or failed.

4. Retrieve Research Report

Endpoint

http
GET /research/{thread_id}/report


Returns the final report as Markdown.

Example

bash
curl http://localhost:8000/research/a1b2c3d4e5f67890/report


To download the generated Markdown file:

bash
curl -OJ "http://localhost:8000/research/a1b2c3d4e5f67890/report?download=true"


The download option returns the saved .md artifact.

5. Retry Failed Research

If a research workflow fails, it can be resumed from its last checkpoint by submitting approval again.

Endpoint

http
POST /research/{thread_id}/feedback


Request Body

json
{
  "approved": true,
  "feedback": ""
}


The application schedules the workflow for execution again.

End-to-End Usage Example

The following sequence demonstrates a complete research session.

Step 1: Start a Research Job
bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "The future of autonomous AI agents",
    "max_analysts": 3
  }'

Step 2: Review the Generated Analysts

Inspect the returned analyst profiles and determine whether their expertise covers the research topic.

Step 3: Approve the Team
bash
curl -X POST http://localhost:8000/research/THREAD_ID/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "approved": true,
    "feedback": ""
  }'

Step 4: Monitor Execution
bash
curl http://localhost:8000/research/THREAD_ID


Continue polling until the research is completed.

Step 5: Download the Report
bash
curl -OJ "http://localhost:8000/research/THREAD_ID/report?download=true"


The completed Markdown report will also be available in the configured artifacts directory.

How It Works
Analyst Generation

The create_analysts node uses structured LLM output to generate a collection of analyst personas.

The generated output is validated using the Perspectives Pydantic model.

Additional checks ensure:

The number of analysts matches the configured limit.
Analyst names are unique.
Analyst roles are unique.
Research Question Generation

Each analyst uses their persona and the research topic to generate relevant interview questions.

The InterviewTurn schema ensures that the model returns:

A research question.
An indication of whether the interview is complete.
Search Query Generation

The conversation is used to generate targeted web search queries.

The SearchQuery schema validates the generated query before retrieval.

Tavily Retrieval

The retrieval module sends the generated search query to the Tavily API.

Retrieved results are:

Validated using the SearchResult schema.
Deduplicated using their URLs.
Filtered to remove empty content.
Truncated according to the configured content limit.
Sorted by relevance score.

The resulting documents are represented using the SourceDocument model.

Expert Answer Generation

The analyst receives the retrieved documents as contextual information.

The LLM uses:

Analyst persona.
Research topic.
Conversation history.
Retrieved source content.

It then generates an expert response.

The process repeats until the interview is complete or the maximum number of responses is reached.

Section Generation

After the interview, the conversation and retrieved documents are passed to the section-generation prompt.

Each analyst produces a research section focused on their assigned perspective.

Report Synthesis

Once all interviews are complete, three report-generation tasks execute:

write_report: Produces the main research body.
write_introduction: Generates the report introduction.
write_conclusion: Generates the report conclusion.

LangGraph coordinates these tasks before passing their results to the finalization node.

Report Finalization

The finalize_report node:

Combines the introduction, research body, and conclusion.
Removes any duplicate sources.
Consolidates source URLs.
Constructs the final Markdown document.
Artifact Generation

The save_report node creates the output directory if necessary and writes the final report to a timestamped Markdown file.

The generated artifact path is stored in the research graph state.

Error Handling

The application includes error handling at several stages.

Component	Error Handling
Search retrieval	Returns a failed retrieval status when Tavily requests fail.
Search validation	Skips malformed search results.
Analyst generation	Validates analyst count and uniqueness.
API	Returns HTTP errors for invalid operations and missing research threads.
Background execution	Records failed job status and exception details.
Report retrieval	Returns HTTP 409 when the report is not ready.
Retrieval Failure Handling

If Tavily retrieval fails, the system records the failure in RetrievalStatus.

The answer-generation node explicitly informs the LLM that retrieval failed and that this should not be interpreted as evidence that no relevant information exists.

This prevents a retrieval failure from being automatically treated as a negative research finding.

Limitations and Considerations

The current implementation provides a functional foundation for multi-agent research, but several aspects should be considered before production deployment.

1. In-Memory Checkpointing

The API uses MemorySaver.

This means checkpoint data is not durable across application restarts. Research workflows may lose their state when the server stops.

A persistent checkpointer, such as a database-backed LangGraph checkpointer, is recommended for production.

2. In-Memory Job Tracking

Research job statuses are stored in a global Python dictionary.

Consequently:

Job tracking is process-local.
State is lost when the application restarts.
Multiple server workers will not share the same job dictionary.

A persistent job store or a distributed task-management solution would improve reliability.

3. Background Task Management

FastAPI BackgroundTasks is suitable for lightweight background execution, but it is not a dedicated distributed job-processing system.

For longer research workflows, consider a dedicated worker architecture.

4. Source Attribution

The current report includes consolidated source URLs but does not enforce inline citations linking individual claims to specific source documents.

A stronger citation mechanism would improve traceability and research verification.

5. Research Quality

The quality of generated reports depends on:

The underlying LLM.
Prompt design.
Search result quality.
Source availability.
Analyst diversity.
Research depth configuration.

Generated content should be reviewed before being treated as authoritative research.

6. API Validation and Security

Additional production safeguards should include:

Authentication and authorization.
Input length and range validation.
Rate limiting.
Request timeouts.
Secure API key management.
More comprehensive logging.
Protection against malicious or misleading retrieved content.
7. Research State and Output Validation

The current implementation relies on the LLM to generate report content and does not perform comprehensive factual verification.

A production implementation should consider claim verification, citation validation, and source-quality assessment.

Future Improvements

Potential enhancements include:

Persistent Checkpointing: Replace in-memory checkpointing with PostgreSQL or another durable storage backend.
Distributed Execution: Introduce Celery, Redis, or another background processing system for scalable research execution.
Frontend Interface: Build a web interface for submitting research topics, reviewing analysts, tracking progress, and downloading reports.
Inline Citations: Associate research claims with their original sources.
Source Quality Assessment: Evaluate sources based on authority, credibility, publication date, and relevance.
Research Deduplication: Detect semantically duplicate findings across analyst sections.
Fact Verification: Introduce an independent verification stage to identify unsupported claims and conflicting evidence.
Research Memory: Maintain reusable knowledge from previous research sessions.
Export Formats: Support PDF, DOCX, and HTML report generation.
Configurable Research Depth: Allow users to customize analyst count, interview turns, and search depth.
Streaming Updates: Provide real-time execution updates through Server-Sent Events or WebSockets.
Observability: Integrate LangSmith or equivalent tracing and monitoring tools.
Human Review of Final Reports: Introduce a final approval stage before publishing or exporting reports.
Conclusion

This project demonstrates how LangGraph can orchestrate a collaborative, multi-agent research workflow with human oversight and iterative web retrieval.

By combining specialized AI analyst personas, targeted Tavily searches, independent research interviews, and automated report synthesis, the system provides a structured approach to exploring complex topics from multiple perspectives.

Its modular architecture separates research orchestration, retrieval, LLM interactions, state management, and API delivery, making it a foundation for building more scalable and sophisticated AI-powered research systems.