"""
eval/synthetic_data.py
-----------------------
Synthetic evaluation dataset for the resume matching POC.

Contains:
  - 1 sample job description (Senior ML Engineer)
  - 10 synthetic resumes spanning strong, partial, and poor matches
  - Manual ground-truth labels for evaluation

Labels:
  1.0 = Good Match
  0.5 = Partial Match
  0.0 = Poor Match

These were manually assigned based on skill overlap and experience relevance,
simulating what a human recruiter would decide. Used to validate that our
automated scores correlate with human judgement (measured via Spearman ρ).
"""

# ---------------------------------------------------------------------------
# Sample Job Description
# ---------------------------------------------------------------------------

SAMPLE_JD = """
Job Title: Senior Machine Learning Engineer

About the Role:
We are looking for a Senior Machine Learning Engineer to join our AI platform team.
You will design, build, and deploy production ML and GenAI systems that power our
core product features.

Required Skills:
- 5+ years of experience in machine learning or AI engineering
- Strong Python proficiency (PyTorch, scikit-learn, or TensorFlow)
- Experience with Large Language Models (LLMs), RAG pipelines, and prompt engineering
- Hands-on experience with LangChain or LlamaIndex
- Vector databases (Pinecone, Weaviate, Chroma, or FAISS)
- MLOps practices: experiment tracking (MLflow), model serving (FastAPI/TorchServe)
- Cloud deployment (AWS SageMaker, GCP Vertex AI, or Azure ML)

Preferred Skills:
- Experience with multi-agent systems (CrewAI, AutoGen, LangGraph)
- Fine-tuning LLMs (LoRA, QLoRA, PEFT)
- Knowledge of embedding models and sentence transformers
- Docker, Kubernetes for model deployment

Responsibilities:
- Build end-to-end ML/GenAI pipelines from data ingestion to production serving
- Lead technical design reviews and mentor junior engineers
- Collaborate with product and data teams to define requirements
- Monitor and improve model performance in production

Seniority: Senior
"""


# ---------------------------------------------------------------------------
# Synthetic Resumes
# ---------------------------------------------------------------------------

SYNTHETIC_RESUMES = [
    # -----------------------------------------------------------------------
    # GOOD MATCHES (label = 1.0)
    # -----------------------------------------------------------------------
    {
        "name": "Alice_Chen_Senior_MLE.txt",
        "label": 1.0,
        "label_text": "Good Match",
        "text": """
Alice Chen | alice@email.com | linkedin.com/in/alice-chen

SUMMARY
Senior ML Engineer with 7 years of experience building production ML and GenAI systems.
Deep expertise in LLMs, RAG pipelines, and multi-agent systems.

SKILLS
Python, PyTorch, TensorFlow, scikit-learn, LangChain, LlamaIndex, RAG, prompt engineering,
fine-tuning (LoRA, QLoRA), sentence transformers, Pinecone, FAISS, Weaviate,
MLflow, FastAPI, Docker, Kubernetes, AWS SageMaker, GCP Vertex AI, large language models,
generative ai, retrieval augmented generation, multi-agent systems

EXPERIENCE
Senior ML Engineer | TechCorp AI | 2021 – Present
- Designed and deployed RAG pipeline serving 10M queries/day using LangChain + Pinecone
- Fine-tuned LLaMA 2 with QLoRA for domain-specific document understanding
- Built multi-agent workflows using LangGraph for enterprise automation
- Led team of 5 engineers; conducted technical design reviews
- Deployed models to AWS SageMaker with MLflow experiment tracking

ML Engineer | DataStartup | 2018 – 2021
- Built recommendation system using scikit-learn and PyTorch (40% CTR improvement)
- Deployed FastAPI model serving layer handling 50K req/min
- Migrated ML infrastructure to GCP Vertex AI

EDUCATION
M.S. Computer Science (ML specialization) | Stanford University | 2018
""",
    },
    {
        "name": "Bob_Sharma_MLOps_Lead.txt",
        "label": 1.0,
        "label_text": "Good Match",
        "text": """
Bob Sharma | bob@email.com

SUMMARY
Lead ML Engineer and MLOps specialist with 6 years of experience.
Strong background in LLM deployment, RAG systems, and production ML infrastructure.

SKILLS
Python, PyTorch, LangChain, large language models, RAG, retrieval augmented generation,
prompt engineering, sentence transformers, Chroma, FAISS, vector database,
MLflow, FastAPI, Docker, Kubernetes, AWS, GCP, Azure, generative ai,
fine-tuning, embeddings, scikit-learn

EXPERIENCE
Lead ML Engineer | EnterpriseAI Co | 2020 – Present
- Architected LLM-powered document analysis system with RAG (LangChain + Chroma)
- Deployed 12 models to production using FastAPI + Docker + Kubernetes
- Set up MLflow tracking for 30+ experiments; reduced model drift incidents by 60%
- Mentored 3 junior ML engineers

Senior ML Engineer | CloudAI | 2018 – 2020
- Built NLP pipelines using BERT and sentence transformers for classification tasks
- Migrated on-prem ML workloads to AWS SageMaker

EDUCATION
B.Tech Computer Science | IIT Delhi | 2018
""",
    },
    {
        "name": "Carol_Nguyen_GenAI_Engineer.txt",
        "label": 1.0,
        "label_text": "Good Match",
        "text": """
Carol Nguyen

SKILLS
Python, PyTorch, scikit-learn, LangChain, LlamaIndex, large language models,
generative ai, RAG, retrieval augmented generation, prompt engineering,
Pinecone, Weaviate, fine-tuning, LoRA, QLoRA, sentence transformers,
multi-agent systems, FastAPI, MLflow, AWS SageMaker, GCP Vertex AI, Docker

EXPERIENCE
GenAI Engineer | AILabs Inc | 2022 – Present (3 years)
- Built agentic RAG platform using LlamaIndex + Pinecone + Weaviate
- Developed multi-agent system (LangChain) for automated research summarisation
- Fine-tuned Mistral 7B with LoRA for financial document Q&A
- Production deployment on GCP Vertex AI with A/B testing framework

ML Engineer | NLP Startup | 2019 – 2022
- Sentence transformer models for semantic search (5 years Python experience total)
- Built scikit-learn classifiers for text categorisation at scale

EDUCATION
M.S. Data Science | Carnegie Mellon | 2019
""",
    },

    # -----------------------------------------------------------------------
    # PARTIAL MATCHES (label = 0.5)
    # -----------------------------------------------------------------------
    {
        "name": "David_Kim_DataScientist.txt",
        "label": 0.5,
        "label_text": "Partial Match",
        "text": """
David Kim | Data Scientist

SUMMARY
Data Scientist with 4 years of experience in predictive modelling and NLP.
Limited exposure to production LLM systems but strong ML fundamentals.

SKILLS
Python, scikit-learn, TensorFlow, pandas, numpy, SQL, NLP, BERT,
transformers, Jupyter, matplotlib, AWS, BigQuery, A/B testing,
machine learning, deep learning, natural language processing

EXPERIENCE
Data Scientist | RetailCo | 2021 – Present
- Built customer churn models with scikit-learn (85% AUC)
- NLP pipeline for product review sentiment analysis using BERT
- Deployed models as REST API on AWS Lambda
- Some exposure to OpenAI API for PoC chatbot

Junior Data Scientist | Analytics Agency | 2020 – 2021
- Exploratory data analysis and feature engineering for ML models

EDUCATION
B.S. Statistics | UC Berkeley | 2020
""",
    },
    {
        "name": "Emma_Patel_BackendEngineer.txt",
        "label": 0.5,
        "label_text": "Partial Match",
        "text": """
Emma Patel | Backend Engineer

SKILLS
Python, FastAPI, Docker, Kubernetes, AWS, PostgreSQL, Redis,
microservices, REST APIs, system design, SQL, Git, CI/CD

EXPERIENCE
Senior Backend Engineer | SaaS Platform | 2020 – Present
- Built high-throughput FastAPI microservices handling 100K req/min
- Kubernetes orchestration and Docker containerisation
- Integrated third-party LLM APIs (OpenAI) for a chatbot feature
- AWS infrastructure (Lambda, EC2, RDS)

Backend Engineer | FinTech Startup | 2018 – 2020
- Python REST APIs for payment processing
- Redis caching layer, PostgreSQL schema design

EDUCATION
B.S. Computer Science | University of Toronto | 2018
""",
    },
    {
        "name": "Frank_Liu_ResearchScientist.txt",
        "label": 0.5,
        "label_text": "Partial Match",
        "text": """
Frank Liu | Research Scientist (NLP)

SKILLS
Python, PyTorch, transformers, BERT, GPT, large language models, NLP,
fine-tuning, sentence transformers, research, academic papers,
natural language processing, machine learning, deep learning

EXPERIENCE
Research Scientist | University AI Lab | 2020 – Present
- Published 4 papers on transformer architectures and fine-tuning methods
- Fine-tuned BERT/GPT models for NLP benchmarks
- Strong theoretical background in LLMs and attention mechanisms
- Limited production deployment experience (mostly Jupyter notebooks)

Research Intern | BigTech Research | 2019
- Contributed to LLM pre-training experiments

EDUCATION
Ph.D. Computer Science (NLP) | MIT | 2020
""",
    },
    {
        "name": "Grace_Park_MLEngineer_Junior.txt",
        "label": 0.5,
        "label_text": "Partial Match",
        "text": """
Grace Park | ML Engineer (2 years experience)

SKILLS
Python, PyTorch, scikit-learn, LangChain, RAG, vector database, FAISS,
large language models, generative ai, prompt engineering, FastAPI, Docker

EXPERIENCE
ML Engineer | AIStartup | 2023 – Present
- Built RAG PoC using LangChain and FAISS (not yet in production)
- Experimented with LLM fine-tuning on small datasets
- FastAPI endpoints for model inference

Graduate Intern | TechCorp | 2022
- scikit-learn models for classification

EDUCATION
B.S. CS with ML Minor | Georgia Tech | 2022
""",
    },

    # -----------------------------------------------------------------------
    # POOR MATCHES (label = 0.0)
    # -----------------------------------------------------------------------
    {
        "name": "Henry_Jones_FrontendDev.txt",
        "label": 0.0,
        "label_text": "Poor Match",
        "text": """
Henry Jones | Frontend Developer

SKILLS
JavaScript, TypeScript, React, Vue.js, Node.js, CSS, HTML, REST APIs,
GraphQL, webpack, Jest, Cypress, Figma, UI/UX, Agile

EXPERIENCE
Senior Frontend Developer | WebAgency | 2019 – Present
- Built responsive React web applications for 10+ enterprise clients
- TypeScript migration of legacy codebase
- Integrated REST and GraphQL APIs from backend services
- Led frontend team of 4

Junior Developer | StartupXYZ | 2017 – 2019
- HTML/CSS/JavaScript UI development

EDUCATION
B.S. Information Technology | State University | 2017
""",
    },
    {
        "name": "Iris_Tan_ProjectManager.txt",
        "label": 0.0,
        "label_text": "Poor Match",
        "text": """
Iris Tan | Senior Project Manager

SKILLS
Project management, Agile, Scrum, JIRA, Confluence, stakeholder management,
risk management, PMP certified, Microsoft Office, Excel, PowerPoint, Tableau

EXPERIENCE
Senior Project Manager | ConsultingFirm | 2017 – Present
- Managed 15+ technology projects with budgets up to $5M
- Cross-functional team coordination (engineering, design, product)
- Risk assessment and mitigation planning
- Client-facing delivery and executive reporting

Project Coordinator | Agency | 2015 – 2017
- Scheduling, resource planning, status reporting

EDUCATION
MBA | London Business School | 2015
B.A. Business Administration | 2013
""",
    },
    {
        "name": "Jake_Williams_DevOpsEngineer.txt",
        "label": 0.0,
        "label_text": "Poor Match",
        "text": """
Jake Williams | DevOps / Platform Engineer

SKILLS
Kubernetes, Docker, Terraform, Ansible, CI/CD, Jenkins, GitHub Actions,
Linux, bash scripting, AWS, GCP, Azure, Prometheus, Grafana,
infrastructure as code, site reliability engineering, networking

EXPERIENCE
Senior DevOps Engineer | CloudInfra Co | 2018 – Present
- Kubernetes cluster management (500+ nodes)
- Terraform IaC for multi-cloud infrastructure
- CI/CD pipelines with Jenkins and GitHub Actions
- SRE practices: SLO definition, incident response, runbooks

DevOps Engineer | StartupOps | 2016 – 2018
- Docker containerisation, AWS infrastructure

EDUCATION
B.S. Computer Science | State University | 2016
""",
    },
]


# ---------------------------------------------------------------------------
# Ground-truth labels for evaluation
# ---------------------------------------------------------------------------

GROUND_TRUTH = {r["name"]: r["label"] for r in SYNTHETIC_RESUMES}
LABEL_TEXT = {r["name"]: r["label_text"] for r in SYNTHETIC_RESUMES}

JD_TITLE = "Senior Machine Learning Engineer"
