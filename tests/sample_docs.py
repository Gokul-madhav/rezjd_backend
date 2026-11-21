"""Representative resume / job description text shared by tests."""

RESUME = """Priya Sharma
priya.sharma@example.com | +91 98765 43210 | linkedin.com/in/priyasharma | github.com/priyasharma

Summary
Software engineer with 3 years of experience building backend services in Python.

Experience
Software Engineer, Acme Analytics, Bengaluru
Jun 2022 - Present
- Worked on a machine learning model for detecting diseases from medical images.
- Built REST APIs with Python and FastAPI used by 4 internal teams.
- Responsible for maintaining PostgreSQL databases and writing SQL queries.
- Improved model performance.

Software Engineering Intern, Beta Labs, Pune
Jan 2022 - May 2022
- Helped with testing a React dashboard and fixing bugs.

Projects
Resume Parser
- Developed a resume parser in Python using spaCy for a college project.

Education
B.Tech in Computer Science, Pune Institute of Technology
2018 - 2022

Skills
Python, FastAPI, PostgreSQL, SQL, React, Git, Docker
"""

JD = """Backend Engineer - Machine Learning Platform

About the role
We are looking for a Backend Engineer to join our ML platform team. You will design and
operate services that serve machine learning models in production.

Responsibilities
- Build and maintain REST APIs in Python.
- Deploy services with Docker and Kubernetes on AWS.
- Work with PostgreSQL and Redis.
- Collaborate with data scientists on model serving.

Requirements
- 2+ years of experience with Python and FastAPI or Django.
- Experience with Docker, Kubernetes and CI/CD.
- Strong SQL skills. Experience with AWS is preferred.
- Bachelor's degree in Computer Science or equivalent.
"""


# A second, non-technical case (used by the cost benchmark).
RESUME_MARKETING = """Arjun Mehta
arjun.mehta@example.com | 98200 12345 | Mumbai

Profile
Marketing executive with two years of experience in social media and content.

Work Experience
Marketing Executive, Brightleaf Foods, Mumbai
July 2023 - Present
- Responsible for the company Instagram and LinkedIn pages.
- Worked on email newsletters sent to customers every month.
- Helped the sales team with brochures and presentations.
- Organised a product launch event in Pune.

Marketing Intern, Citylight Media, Mumbai
January 2023 - June 2023
- Assisted with writing blog posts and captions.
- Did competitor research for client pitches.

Education
BBA, Marketing, Mumbai Commerce College
2020 - 2023

Skills
Canva, Mailchimp, MS Excel, Content Writing, Social Media
"""

JD_MARKETING = """Digital Marketing Specialist

About the role
We are looking for a Digital Marketing Specialist to plan and run campaigns across paid and
organic channels for our consumer brand.

Responsibilities
- Plan, run and report on campaigns across Google Ads and Meta Ads.
- Own the content calendar for social media and email marketing.
- Track performance in Google Analytics and report on ROI every month.
- Work with design and sales teams on launches.

Requirements
- 2-4 years of experience in digital marketing.
- Hands-on experience with Google Ads, Meta Ads Manager and Google Analytics.
- Strong copywriting skills and experience with SEO.
- Experience with an email tool such as Mailchimp or HubSpot.
- Bachelor's degree in Marketing or a related field.
"""

ANSWER_MARKETING = (
    "I ran two small boosted-post campaigns on Instagram through Meta Ads Manager for the launch. "
    "I have not used Google Ads. I check Google Analytics for the newsletter landing page but I "
    "do not build reports in it. I write all the newsletter copy myself in Mailchimp."
)
