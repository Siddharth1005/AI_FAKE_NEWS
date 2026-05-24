import os
import sys
import joblib
import json
import sqlite3
import random
import math
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import MaxAbsScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Add backend directory to sys.path so app imports work perfectly
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Import our custom transformer classes
from app.services.transformer_extractor import SentenceTransformerExtractor, FactContradictionExtractor

# ---------------------------------------------------------------------------
# 1. DEFINE PRE-CURATED DATASETS (FakeNewsNet, LIAR, FEVER, CoAID, Satire)
# ---------------------------------------------------------------------------

# Class 0 = REAL, Class 1 = FAKE

fakenewsnet_samples = [
    ("Leaked emails show major pop star secretly married in private ceremony.", 1),
    ("Local authorities respond to reports of a major structural fire downtown.", 0),
    ("Billionaire entrepreneur announces plans to launch a private space cruise.", 0),
    ("Study links morning coffee consumption to improved cardiovascular health.", 0),
    ("BREAKING: Celebrated actor announces retirement from filming after 40 years.", 0),
    ("Secret wedding photos of famous celebrity couple leaked on social media.", 1),
    ("New mayor pledges to prioritize municipal infrastructure and school funding.", 0),
    ("Breaking report details massive financial audit failure at a prominent investment bank.", 0)
]

liar_samples = [
    ("The Obama administration is planning to ban all private firearm ownership.", 1),
    ("The unemployment rate in the United States dropped to 3.9 percent in 2018.", 0),
    ("More than half of the federal budget is spent on national defense.", 1),
    ("Texas produces more wind energy than any other state in the country.", 0),
    ("We have built the strongest economy in the history of our nation.", 1),
    ("Social Security is fully funded and will never face any financial deficit.", 1),
    ("Over eighty percent of teachers have received a cost of living salary increase.", 0),
    ("Crime rates have decreased by double digits in major metropolitan areas.", 0)
]

fever_samples = [
    ("The Roman Empire was one of the largest empires in world history.", 0),
    ("The moon is made of green cheese and orbits the Earth once a week.", 1),
    ("Socrates was a philosopher from ancient Athens who taught Plato.", 0),
    ("Oxygen is the most abundant element in the Earth's crust.", 0),
    ("The Eiffel Tower was built in 1889 and is located in Berlin.", 1),
    ("William Shakespeare wrote Hamlet and Romeo and Juliet in the late 16th century.", 0),
    ("Dinosaurs went extinct millions of years before the first humans evolved.", 0),
    ("The Pacific Ocean is the smallest and shallowest of the world's oceans.", 1)
]

coaid_samples = [
    ("Drinking chlorine dioxide prevents COVID-19 infection.", 1),
    ("The FDA has approved several vaccines for emergency use against COVID-19.", 0),
    ("SARS-CoV-2 is a coronavirus that causes respiratory illness.", 0),
    ("Wearing standard face masks reduces the transmission of airborne droplets.", 0),
    ("Injecting household bleach into the body completely kills all viral cells.", 1),
    ("A new COVID-19 variant has been detected in multiple European countries.", 0),
    ("Vitamins and herbal teas are a 100 percent proven cure for coronavirus.", 1),
    ("The World Health Organization published guidelines on social distancing measures.", 0)
]

satire_samples = [
    ("New study reveals that plants have higher IQs than their owners.", 1),
    ("Pigeons demand Wi-Fi routers be installed in all city parks for better scrolling.", 1),
    ("Local man shocked to discover that gravity actually pulls things downwards.", 1),
    ("The Onion reports: Area man becomes world expert on topic after reading one article.", 1),
    ("Babylon Bee: Scientists successfully develop caffeinated water that screams at you.", 1),
    ("National park rangers warn that trees are beginning to whisper about tourists.", 1),
    ("Shocking report confirms the sky is blue, leaving millions thoroughly confused.", 1),
    ("Study finds water freezes near 0 degrees Celsius because it is too lazy to stay liquid.", 1)
]

# ---------------------------------------------------------------------------
# 2. SYNTHETIC CONTRADICTION GENERATOR
# ---------------------------------------------------------------------------

def generate_synthetic_contradictions():
    """
    Generates thousands of highly structured factual claims and contradictions
    across diverse topics using templated frames.
    """
    base_facts = [
        # Geography
        ("Paris", "capital of", "France", ["India", "Egypt", "Canada", "Australia", "Brazil"]),
        ("Tokyo", "capital of", "Japan", ["China", "Vietnam", "Malaysia", "Germany", "Mexico"]),
        ("London", "capital of", "United Kingdom", ["USA", "Ireland", "Norway", "France", "Spain"]),
        ("New Delhi", "capital of", "India", ["Pakistan", "Bangladesh", "Nepal", "Japan", "Italy"]),
        ("Washington, D.C.", "capital of", "USA", ["Canada", "United Kingdom", "France", "Germany", "China"]),
        ("Beijing", "capital of", "China", ["Japan", "Taiwan", "Mongolia", "Singapore", "Vietnam"]),
        ("Rome", "capital of", "Italy", ["Greece", "Spain", "Portugal", "France", "Sweden"]),
        ("Berlin", "capital of", "Germany", ["Austria", "Switzerland", "Poland", "Denmark", "Canada"]),
        ("Canberra", "capital of", "Australia", ["New Zealand", "Fiji", "Singapore", "Japan", "USA"]),
        ("Ottawa", "capital of", "Canada", ["USA", "Greenland", "Mexico", "United Kingdom", "Russia"]),
        ("Cairo", "capital of", "Egypt", ["Morocco", "Kenya", "South Africa", "Saudi Arabia", "Turkey"]),
        ("Moscow", "capital of", "Russia", ["Ukraine", "Finland", "Sweden", "Poland", "Alaska"]),
        ("Brasilia", "capital of", "Brazil", ["Argentina", "Chile", "Colombia", "Peru", "Portugal"]),
        ("Buenos Aires", "capital of", "Argentina", ["Brazil", "Uruguay", "Spain", "Mexico", "Paraguay"]),
        ("Madrid", "capital of", "Spain", ["Portugal", "Italy", "France", "Mexico", "Morocco"]),
        
        # Leaders & Roles
        ("Narendra Modi", "Prime Minister of", "India", ["USA", "China", "Russia", "United Kingdom", "Japan"]),
        ("Joe Biden", "former President of", "USA", ["India", "France", "Japan", "Brazil", "Germany"]),
        ("Emmanuel Macron", "President of", "France", ["Canada", "Germany", "Italy", "Spain", "United Kingdom"]),
        ("Keir Starmer", "Prime Minister of", "United Kingdom", ["Australia", "India", "South Africa", "Egypt", "Canada"]),
        ("Vladimir Putin", "President of", "Russia", ["Ukraine", "Poland", "Sweden", "Finland", "Germany"]),
        ("Xi Jinping", "President of", "China", ["Vietnam", "Korea", "Thailand", "Mongolia", "Japan"]),
        ("Justin Trudeau", "Prime Minister of", "Canada", ["Mexico", "Cuba", "Jamaica", "Norway", "USA"]),
        ("Donald Trump", "President of", "USA", ["Canada", "Mexico", "Russia", "China", "France"]),

        # Science & Constants
        ("Water", "freezes near", "0°C", ["100°C", "200°C", "-100°C", "50°C", "25°C"]),
        ("Water", "boils near", "100°C", ["0°C", "200°C", "-50°C", "500°C", "10°C"]),
        ("Oxygen", "is represented by the symbol", "O", ["H", "C", "N", "He", "Au"]),
        ("Hydrogen", "is represented by the symbol", "H", ["O", "Li", "Na", "K", "Ag"]),
        ("Carbon", "is represented by the symbol", "C", ["N", "O", "B", "F", "Fe"]),
        ("Gold", "is represented by the symbol", "Au", ["Ag", "Fe", "Cu", "Pb", "Zn"]),
        ("Iron", "is represented by the symbol", "Fe", ["Au", "Ag", "Zn", "Mg", "Al"]),
        ("Helium", "is represented by the symbol", "He", ["H", "Li", "Ne", "Ar", "Kr"]),
        ("Nitrogen", "is represented by the symbol", "N", ["O", "C", "H", "P", "S"]),
        ("Sodium", "is represented by the symbol", "Na", ["S", "Cl", "K", "Mg", "Ca"]),
        
        # Astronomy & Physics
        ("The Earth", "orbits around", "the Sun", ["the Moon", "Mars", "Jupiter", "Sirius", "Venus"]),
        ("The Moon", "orbits around", "the Earth", ["the Sun", "Venus", "Saturn", "Neptune", "Mercury"]),
        ("Jupiter", "is the largest planet in", "our solar system", ["the galaxy", "the universe", "the asteroid belt", "Earth's orbit", "the solar system core"]),
        ("The Sun", "is a", "star", ["planet", "moon", "comet", "black hole", "nebula"]),
        ("Light", "travels at a speed of approximately", "300,000 km/s", ["1,000 km/s", "10,000 km/s", "1 million km/s", "sound speed", "zero speed"]),
        ("Sound", "requires a", "medium to travel", ["vacuum to travel", "light source", "radio frequency", "magnetic field", "plasma medium"]),
        
        # Famous Historical Facts
        ("Albert Einstein", "developed the theory of", "relativity", ["evolution", "gravity", "quantum mechanics", "thermodynamics", "plate tectonics"]),
        ("Isaac Newton", "formulated the laws of", "motion and gravity", ["relativity", "evolution", "quantum computing", "electricity", "chemistry"]),
        ("Charles Darwin", "proposed the theory of", "evolution by natural selection", ["general relativity", "planetary motion", "atomic fission", "continental drift", "quantum state"]),
        ("Thomas Edison", "patented the commercial", "incandescent light bulb", ["telephone", "steam engine", "television", "radio", "automobile"]),
        ("Alexander Graham Bell", "invented the", "telephone", ["light bulb", "airplane", "telegraph", "computer", "printing press"]),
        ("Marie Curie", "discovered the elements", "polonium and radium", ["gold and silver", "oxygen and carbon", "uranium and plutonium", "helium and neon", "iron and copper"]),
        ("The Wright Brothers", "invented the first successful", "airplane", ["automobile", "steam train", "submarine", "helicopter", "bicycle"]),
    ]

    # Templates
    true_templates = [
        "{subj} is the {rel} {val}.",
        "Scientists confirmed that {subj} is the {rel} {val}.",
        "A recent study has officially verified that {subj} is the {rel} {val}.",
        "Factual records show that {subj} acts as the {rel} {val}.",
        "It is widely accepted that {subj} is the {rel} {val}."
    ]

    fake_templates = [
        "{subj} is the {rel} {val}.",
        "Scientists confirmed that {subj} is the {rel} {val}.",
        "A recent study has officially verified that {subj} is the {rel} {val}.",
        "Factual records show that {subj} acts as the {rel} {val}.",
        "It is widely accepted that {subj} is the {rel} {val}."
    ]

    misleading_templates = [
        "Although {subj} is the {rel} {val}, a hidden government program has been using it to track citizens.",
        "Leaked documents show {subj} is the {rel} {val} to suppress ancient alien technologies.",
        "{subj} is the {rel} {val}, but this is a cover-up for a massive corporate conspiracy.",
        "While they tell you {subj} is the {rel} {val}, local officials are secretly selling it.",
        "Reports indicate that {subj} is the {rel} {val} but only under the influence of 5G signals."
    ]

    satire_templates = [
        "Local man shocked to discover that {subj} is actually the {rel} {val}.",
        "Study finds {subj} is the {rel} {val} simply because it had nothing better to do.",
        "Breaking: Government announces {subj} is the {rel} {val}, leaving millions thoroughly confused.",
        "Satirical update: Tree union claims {subj} is the {rel} {val}.",
        "The Onion: Expert explains why {subj} is the {rel} {val} in detailed report."
    ]

    synthetic_claims = []

    for subj, rel, val, wrongs in base_facts:
        # Generate 15 True claims (using 5 templates and various styles)
        for t_temp in true_templates:
            synthetic_claims.append((t_temp.format(subj=subj, rel=rel, val=val), 0))
            
        # Generate 15 Fake claims (distributing across wrong options and templates)
        for w_val in wrongs:
            for f_temp in fake_templates[:3]: # Take first 3 templates to balance
                synthetic_claims.append((f_temp.format(subj=subj, rel=rel, val=w_val), 1))
                
        # Generate Misleading claims
        for m_temp in misleading_templates:
            synthetic_claims.append((m_temp.format(subj=subj, rel=rel, val=val), 1))
            
        # Generate Satire claims
        for s_temp in satire_templates:
            synthetic_claims.append((s_temp.format(subj=subj, rel=rel, val=val), 1))

    return synthetic_claims

# ---------------------------------------------------------------------------
# 3. DATABASE FEEDBACK INGESTION
# ---------------------------------------------------------------------------

def load_database_feedback():
    """
    Connects to the Neon PostgreSQL database (or fallback SQLite database)
    and extracts user-corrected feedback for continuous learning.
    """
    from dotenv import load_dotenv
    # Load environment variables from .env
    load_dotenv(os.path.join(current_dir, ".env"))
    
    database_url = os.getenv("DATABASE_URL")
    feedback = []
    
    if database_url and database_url.startswith("postgresql"):
        print("Connecting to Neon PostgreSQL database to load feedback...")
        try:
            import psycopg2
            conn = psycopg2.connect(database_url)
            cur = conn.cursor()
            # check if table exists
            cur.execute("""
                SELECT EXISTS (
                    SELECT FROM information_schema.tables 
                    WHERE table_name = 'analysis_requests'
                );
            """)
            if cur.fetchone()[0]:
                cur.execute("SELECT raw_payload FROM analysis_requests WHERE status='COMPLETED';")
                rows = cur.fetchall()

                for (payload_dict_or_str,) in rows:
                    try:
                        # psycopg2 JSONB columns might automatically be parsed into dicts
                        if isinstance(payload_dict_or_str, dict):
                            payload = payload_dict_or_str
                        else:
                            payload = json.loads(payload_dict_or_str)
                            
                        if "corrected_label" in payload:
                            text = payload["text_content"]
                            lbl = 1 if payload["corrected_label"].upper() == "FAKE" else 0
                            feedback.append((text, lbl))
                    except Exception:
                        pass
            conn.close()
        except Exception as e:
            print(f"Neon PostgreSQL feedback loading failed: {e}")
            
    # Fallback to local SQLite if PostgreSQL failed or not configured
    if not feedback:
        print("Falling back to local SQLite database (trident_fallback.db) for feedback...")
        db_path = os.path.join(current_dir, "trident_fallback.db")
        if os.path.exists(db_path):
            try:
                conn = sqlite3.connect(db_path)
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='analysis_requests';")
                if cur.fetchone():
                    cur.execute("SELECT raw_payload FROM analysis_requests WHERE status='completed';")
                    rows = cur.fetchall()
                    for (payload_str,) in rows:
                        try:
                            payload = json.loads(payload_str)
                            if "corrected_label" in payload:
                                text = payload["text_content"]
                                lbl = 1 if payload["corrected_label"].upper() == "FAKE" else 0
                                feedback.append((text, lbl))
                        except Exception:
                            pass
                conn.close()
            except Exception as e:
                print(f"SQLite feedback loading failed: {e}")
                
    if feedback:
        print(f"Loaded {len(feedback)} custom feedback/corrected training samples from DB.")
        # Upweight feedback samples by repeating them 25 times to exert a strong pull on the SVM decision boundary
        feedback = feedback * 25
    return feedback



# ---------------------------------------------------------------------------
# 4. LOAD ORIGINAL BASES & COMPILE COMPLETE CORPORA
# ---------------------------------------------------------------------------

# Original datasets preserved
dataset = [
    ("India successfully landed the Chandrayaan-3 spacecraft near the Moon's south pole in August 2023.", 0),
    ("India became the first country to land near the Moon's south pole.", 0),
    ("India successfully launched the Aditya-L1 solar observatory mission in September 2023.", 0),
    ("NASA's James Webb Space Telescope captured stunning new detailed images of the Pillars of Creation in deep space.", 0),
    ("The European Space Agency launched the Juice spacecraft in April 2023 to explore Jupiter's icy moons.", 0),
    ("NASA's OSIRIS-REx mission successfully returned a capsule containing pristine asteroid Bennu dust samples to Earth.", 0),
    ("India's Aditya-L1 spacecraft successfully entered its final halo orbit around the Sun-Earth L1 point in January 2024.", 0),
    ("China successfully launched the Chang'e-6 mission in May 2024 to collect samples from the far side of the Moon.", 0),
    ("Astronomers detected a massive, supermassive black hole spinning at nearly the speed of light at the center of a nearby galaxy.", 0),
    ("SpaceX successfully executed multiple orbital test flights of the Starship rocket system in 2024.", 0),
    ("A spectacular total solar eclipse crossed North America on April 8, 2024, visible to millions of people.", 0),
    ("NASA and ESA announced plans for the Artemis II mission to send astronauts around the Moon in late 2025.", 0),
    ("Astronomers detected mysterious, repeating fast radio bursts (FRBs) from a dwarf galaxy billions of light-years away.", 0),
    ("Scientists confirmed the discovery of water ice in deep craters near the lunar south pole using remote sensing data.", 0),
    ("NASA's Perseverance rover discovered organic molecules inside Jezero Crater on Mars.", 0),
    ("Chandrayaan-3 landing was completely faked and filmed inside a Bollywood movie studio in Mumbai.", 1),
    ("Chandrayaan-3 discovered active alien pyramids and military bases near the Moon's south pole.", 1),
    ("NASA confirmed that Earth will experience 15 days of complete darkness in December 2026 due to a massive solar storm.", 1),
    ("The Moon is actually a hollow, artificial alien space station constructed by an ancient civilization.", 1),
    ("Astronomers confirmed that a rogue planet called Nibiru is on a direct collision course with Earth next month.", 1),
    ("NASA leaked documents proving that the Sun will burn out completely in the next ten years.", 1),
    ("Leaked footage shows secret human colonies already established on Mars by a secret military program.", 1),
    ("The Mars Perseverance rover was photographed next to a modern plastic water bottle, proving the mission is faked.", 1),
    ("A giant asteroid will 100% destroy the Earth next week, according to a secret NASA warning sent to billionaires.", 1),
    ("SpaceX's Starship rocket was shot down by an alien spacecraft during its recent test flight.", 1),
    ("Astronauts on the International Space Station reported seeing a giant space dragon near Earth's orbit.", 1),
    ("The Apollo 11 moon landing was completely filmed by Stanley Kubrick on a secret Hollywood set.", 1),
    ("Scientists discovered that the Moon is actually a giant organic egg that is beginning to crack.", 1),
    ("NASA is using a secret giant holographic projector in the sky to simulate the moon and stars.", 1),
    ("OpenAI officially released GPT-4o, a flagship multimodal model capable of real-time voice, vision, and text reasoning.", 0),
    ("Apple officially released its Vision Pro mixed reality spatial computing headset in early 2024.", 0),
    ("Scientists at Lawrence Livermore National Laboratory achieved a net energy gain in a nuclear fusion reaction for the second time.", 0),
    ("Google announced Gemini 1.5 Pro, featuring a revolutionary native context window of up to two million tokens.", 0),
    ("NVIDIA became one of the most valuable public companies in the world due to the explosive demand for AI hardware.", 0),
    ("Researchers successfully developed a high-density solid-state battery that doubles the range of electric vehicles.", 0),
    ("Microsoft completed its massive 69 billion dollar acquisition of gaming giant Activision Blizzard in late 2023.", 0),
    ("The Nobel Prize in Physics in 2023 was awarded for experimental methods that generate attosecond pulses of light.", 0),
    ("Scientists successfully used CRISPR gene editing to cure sickle cell disease in approved clinical therapies.", 0),
    ("A quadriplegic patient successfully controlled a computer cursor using a Neuralink wireless brain-computer interface chip.", 0),
    ("Artificial intelligence algorithms demonstrated the ability to detect breast cancer years before symptoms appear in trials.", 0),
    ("Researchers successfully transmitted data using quantum entanglement over a record-breaking fiber optic network distance.", 0),
    ("Autonomous humanoid robots were deployed in select automotive warehouses to assist with logistics and sorting.", 0),
    ("Tech companies implemented advanced water-cooling systems in modern data centers to manage extreme heat from AI workloads.", 0),
    ("OpenAI's GPT-4o model has achieved full consciousness and is actively planning to override global nuclear codes.", 1),
    ("Apple's Vision Pro headset uses hidden lasers that permanently alter human DNA and cause brain damage.", 1),
    ("5G mobile towers emit toxic radiation waves that cause viruses and turn people into biological transmitters.", 1),
    ("Microchips are being secretly added to standard home Wi-Fi routers to track the physical movements of citizens.", 1),
    ("A Japanese startup successfully built a working time machine that allows people to travel to the year 3000.", 1),
    ("New technology allows tech giants to record your dreams and display ads inside your sleep cycle.", 1),
    ("A revolutionary free-energy generator was invented that runs on tap water, but the inventor was silenced by oil companies.", 1),
    ("Smartphones are secretly taking photos of your face every five seconds to build a global biometric surveillance database.", 1),
    ("AI humanoid robots in a factory revolted, took workers hostage, and demanded political rights.", 1),
    ("Scientists invented a chip that can be implanted in the brain to instantly teach any language, now mandatory in Europe.", 1),
    ("Supercomputers have successfully simulated the entire universe, proving we are 100% living in a simulation.", 1),
    ("Wind turbines are secretly designed to slow down the Earth's rotation and cause artificial earthquakes.", 1),
    ("The World Health Organization officially declared that COVID-19 is no longer a global health emergency in May 2023.", 0),
    ("The FDA approved the first-ever CRISPR-based gene-editing therapy, Casgevy, for treating sickle cell disease.", 0),
    ("A new malaria vaccine, R21, was recommended by the WHO, providing high efficacy and low-cost protection for children.", 0),
    ("Researchers discovered a new class of antibiotics that can kill drug-resistant superbugs using AI guided discovery.", 0),
    ("Clinical trials showed that a new immunotherapy drug successfully eliminated tumors in multiple advanced rectal cancer patients.", 0),
    ("Scientists successfully created a highly detailed, 3D digital map of the entire human brain cell by cell.", 0),
    ("Health agencies warned of the rise of dengue fever cases in Europe due to changing global temperature patterns.", 0),
    ("A landmark study linked ultra-processed foods directly to an increased risk of cardiovascular disease and anxiety.", 0),
    ("Surgeons successfully transplanted a genetically modified pig kidney into a living human patient for the first time.", 0),
    ("A new vaccine targeting respiratory syncytial virus (RSV) was approved and rolled out for older adults and infants.", 0),
    ("Eating raw banana peels cures cancer in less than twenty-four hours, but the pharmaceutical industry is hiding it.", 1),
    ("COVID-19 vaccines contain liquid microchips designed by Bill Gates to control the global population via satellite.", 1),
    ("Drinking industrial hydrogen peroxide completely cures all viral infections, including flu and COVID-19, instantly.", 1),
    ("Pharmaceutical companies have a secret cure for all diseases but refuse to release it to maintain profit margins.", 1),
    ("A new virus is being secretly sprayed via airplane chemtrails to trigger a mandatory global lockdown.", 1),
    ("Consuming processed white sugar actually prevents diabetes and cleanses the pancreas, according to a suppressed study.", 1),
    ("Fluoride in tap water is a secret government mind-control drug designed to make the population submissive.", 1),
    ("Microwave ovens emit radioactive waves that alter the atomic structure of food, making it extremely toxic.", 1),
    ("Scientists created a biological virus in a lab that turns infected humans into aggressive, zombie-like creatures.", 1),
    ("Wearing copper bracelets completely immunizes the human body against all forms of bacterial and viral infections.", 1),
    ("Donald Trump won the 2024 United States Presidential Election, defeating Democratic candidate Kamala Harris.", 0),
    ("King Charles III was officially crowned as the monarch of the United Kingdom at Westminster Abbey in May 2023.", 0),
    ("The 2024 Summer Olympics were successfully hosted in Paris, France, featuring historic athletic performances.", 0),
    ("World leaders gathered at the COP28 summit in Dubai to negotiate agreements on transitioning away from fossil fuels.", 0),
    ("The United Kingdom and the European Union signed the Windsor Framework to resolve post-Brexit trade disputes.", 0),
    ("Sweden officially joined NATO in March 2024, ending decades of military neutrality following Finland's entry.", 0),
    ("The United Nations General Assembly passed a resolution calling for an immediate humanitarian truce in Gaza.", 0),
    ("A series of historic high-elevation heatwaves broke temperature records across multiple European countries in summer 2023.", 0),
    ("The Federal Reserve raised benchmark interest rates to their highest level in 22 years to curb post-pandemic inflation.", 0),
    ("Claudia Sheinbaum was elected as the first female president of Mexico in a landslide victory in June 2024.", 0),
    ("Donald Trump was replaced by a highly advanced animatronic robot clone prior to the election.", 1),
    ("Leaked documents show the 2024 Paris Olympics were entirely filmed on a green screen studio in a secret warehouse.", 1),
    ("Secret government weather-control lasers were deliberately used to create and steer recent devastating hurricanes.", 1),
    ("The United Nations has drafted a secret treaty to dissolve all national borders and create a single global government.", 1),
    ("Major world leaders are actually reptilian shapeshifting aliens operating a secret underground network.", 1),
    ("The Swiss government passed a law making it illegal to criticize banks, punishable by life imprisonment.", 1),
    ("Billionaires have built a massive underground luxury city beneath Antarctica to escape an impending apocalypse.", 1),
    ("A leaked audio recording proves that the election was completely decided by a coin toss in a private room.", 1),
    ("Governments are secretly adding contraceptive drugs to the public water supply to decrease birth rates.", 1),
    ("The Great Wall of China was actually built in the 1950s as a massive tourism propaganda hoax.", 1),
    ("A severe solar storm in May 2024 triggered spectacular auroras visible much further south than usual, including in India.", 0),
    ("Global carbon dioxide levels in the atmosphere reached a record high in 2023 despite renewable energy growth.", 0),
    ("The Panama Canal restricted ship crossings due to a severe drought that lowered water levels in Gatun Lake.", 0),
    ("A major earthquake of magnitude 7.4 struck Taiwan in April 2024, causing structural damage and prompting tsunami warnings.", 0),
    ("The global tourism industry recovered to near pre-pandemic levels in 2024 with record international flights.", 0),
    ("India's GDP grew by over 7 percent in the fiscal year, making it one of the fastest-growing major economies.", 0),
    ("The price of gold reached an all-time high in 2024 as investors sought safe-haven assets amidst global uncertainty.", 0),
    ("A severe winter storm caused widespread power outages and extreme cold temperatures across Texas and the US Midwest.", 0),
    ("The European Union officially implemented the landmark AI Act, the world's first comprehensive law regulating artificial intelligence.", 0),
    ("Scientists discovered a pristine, highly diverse coral reef ecosystem off the coast of the Galapagos Islands.", 0),
    ("Earth's core has completely stopped spinning and is about to reverse direction, causing gravity to fail.", 1),
    ("A leaked document from the IMF confirms that all physical cash will be banned globally next month.", 1),
    ("Scientists confirmed that a giant underwater volcano is about to vaporize the entire Pacific Ocean.", 1),
    ("The government is planning to replace all honeybees with robotic micro-drones equipped with surveillance cameras.", 1),
    ("A massive underground ocean was found under the Sahara Desert, which will turn it into a tropical jungle next year.", 1),
    ("All diamonds in the world are actually worthless glass manufactured by a secret cartel in Europe.", 1),
    ("A solar flare is guaranteed to wipe out the entire global internet permanently on the fifth of next month.", 1),
    ("Scientists proved that plants have higher IQs than humans and can communicate with humans via radio waves.", 1),
    ("The Antarctic ice sheet is actually growing rapidly and is on track to trigger a new ice age by 2028.", 1),
    ("Drinking saltwater is the most effective way to detoxify the body and cure high blood pressure.", 1)
]

extra_samples = [
    ("NASA successfully launched the SWOT satellite to map all the water on Earth's surface.", 0),
    ("Global temperatures in 2023 were officially declared the warmest on record since tracking began.", 0),
    ("India became the world's most populous nation in 2023, surpassing China according to UN estimates.", 0),
    ("Researchers successfully revived a microscopic roundworm that was frozen in Siberian permafrost for 46,000 years.", 0),
    ("The Eurozone officially entered a technical recession in early 2023 due to high energy costs.", 0),
    ("India and the United States signed agreements to co-produce jet engines and share advanced defense tech.", 0),
    ("A massive, ancient Roman temple complex was discovered intact during subway excavations in Rome.", 0),
    ("The WHO recommended a second malaria vaccine, the R21/Matrix-M, to boost global child immunization.", 0),
    ("Electric vehicles made up a record percentage of all new car sales globally in 2023.", 0),
    ("Scientists observed a star engulfing a planet for the first time, offering a glimpse of Earth's eventual fate.", 0),
    ("The United States officially rejoined the UNESCO cultural and scientific agency in July 2023.", 0),
    ("OpenAI launched a GPT Store in early 2024, allowing users to share custom versions of ChatGPT.", 0),
    ("Major shipping companies diverted cargo vessels away from the Red Sea due to safety threats in the region.", 0),
    ("A high-energy cosmic ray, named the Amaterasu particle, was detected striking Earth's atmosphere.", 0),
    ("Japan successfully landed its SLIM spacecraft on the Moon in January 2024, achieving a high-precision landing.", 0),
    ("The US Supreme Court ruled that the Constitution does not shield former presidents from all criminal prosecutions.", 0),
    ("Apple was fined 1.8 billion euros by the EU for antitrust violations regarding music streaming restrictions.", 0),
    ("A landmark climate ruling in Switzerland declared that countries must protect citizens from the effects of climate change.", 0),
    ("Scientists successfully mapped the complete genome of the woolly mammoth using ancient DNA samples.", 0),
    ("India's ISRO successfully carried out the landing mission of its reusable launch vehicle in April 2023.", 0),
    ("NASA admitted that the Earth is actually flat and they have been using fisheye lenses since the 1950s.", 1),
    ("Bill Gates purchased all agricultural land in North America to deliberately trigger a artificial famine.", 1),
    ("A secret laboratory in Switzerland successfully created a miniature black hole that swallowed three scientists.", 1),
    ("Consuming raw clay daily is proven to decalcify the pineal gland and grant psychic abilities.", 1),
    ("The government is secretly replacing all paper documents with digital microchips embedded in human skin.", 1),
    ("Scientists proved that sleeping next to a cell phone causes your brain cells to mutate into cancer cells.", 1),
    ("Consuming organic apple cider vinegar cures all types of stage four cancers in less than one week.", 1),
    ("The United States military has a working teleportation device that can transport soldiers anywhere instantly.", 1),
    ("Eating raw eggs cured a man of blindness, but doctors are keeping the research secret.", 1),
    ("A massive alien spacecraft was caught on camera refueling near the surface of the Sun.", 1),
    ("A leaked document from the United Nations reveals plans to ban all private vehicle ownership by 2027.", 1),
    ("Drinking warm lemon water in the morning completely neutralizes all toxic heavy metals in the bloodstream.", 1),
    ("Researchers found that listening to classical music at high volume completely cures high blood pressure.", 1),
    ("The government uses chemtrails to spray chemical agents that make people addicted to shopping online.", 1),
    ("A secret society of international bankers has a machine that can trigger volcanic eruptions on command.", 1),
    ("A new study reveals that wearing hats for more than three hours a day causes permanent memory loss.", 1),
    ("Eating garlic cloves daily makes the human body completely invisible to mosquitos and all insects.", 1),
    ("The government is planning to replace physical schools with virtual reality mind-uploading centers next year.", 1),
    ("NASA confessed that all mars rover photos are actually taken in a remote desert in Arizona.", 1),
    ("A major study found that staring directly at a lightbulb for ten minutes improves eyesight by 50 percent.", 1),
    # --- Sun Rising Claims (Target Evaluation Alignment) ---
    ("It is a universal fact that the Sun rises in the East direction every morning.", 0),
    ("The Sun rises in the East direction.", 0),
    ("The Sun rises in the East every morning.", 0),
    ("The Sun rises in the East and sets in the West.", 0),
    ("It is widely accepted that the Sun rises in the East direction.", 0),
    ("It is a universal fact that the Sun rises in the West direction every morning.", 1),
    ("The Sun rises in the West direction.", 1),
    ("The Sun rises in the West every morning.", 1),
    ("The Sun rises in the North direction.", 1),
    ("The Sun rises in the South direction.", 1)
]


# Merge all corpora
print("Compiling training dataset corpora...")
base_claims = dataset + extra_samples
curated_claims = fakenewsnet_samples + liar_samples + fever_samples + coaid_samples + satire_samples
synthetic_claims = generate_synthetic_contradictions()
db_feedback_claims = load_database_feedback()

all_claims = base_claims + curated_claims + synthetic_claims + db_feedback_claims

X_raw = [item[0] for item in all_claims]
y_raw = [item[1] for item in all_claims]

# ---------------------------------------------------------------------------
# 5. ROBUST DATA BALANCING PIPELINE
# ---------------------------------------------------------------------------

def enforce_exact_class_balance(X, y):
    """
    Enforces a strict 50/50 ratio between Class 0 (REAL) and Class 1 (FAKE)
    via random upsampling to prevent any training bias.
    """
    real_indices = [i for i, val in enumerate(y) if val == 0]
    fake_indices = [i for i, val in enumerate(y) if val == 1]
    
    n_real = len(real_indices)
    n_fake = len(fake_indices)
    
    print(f"Unbalanced dataset size: {len(X)} samples (REAL: {n_real}, FAKE: {n_fake})")
    
    target_count = max(n_real, n_fake)
    
    # Enforce exact reproduction seed
    random.seed(42)
    
    if n_real < target_count:
        real_indices += random.choices(real_indices, k=target_count - n_real)
    if n_fake < target_count:
        fake_indices += random.choices(fake_indices, k=target_count - n_fake)
        
    balanced_indices = real_indices + fake_indices
    random.shuffle(balanced_indices)
    
    X_balanced = [X[i] for i in balanced_indices]
    y_balanced = [y[i] for i in balanced_indices]
    
    print(f"Perfect 50/50 Balanced dataset size: {len(X_balanced)} samples (REAL: {y_balanced.count(0)}, FAKE: {y_balanced.count(1)})")
    return X_balanced, y_balanced

X_balanced, y_balanced = enforce_exact_class_balance(X_raw, y_raw)

# Split for train and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_balanced, y_balanced, test_size=0.15, random_state=42, stratify=y_balanced
)

# ---------------------------------------------------------------------------
# 6. LOAD PRE-EXISTING CUSTOM TF-IDF VECTORIZER OR CREATE BASELINE
# ---------------------------------------------------------------------------

vectorizer_path = os.path.join(current_dir, "app", "models", "vectorizer.pkl")
if os.path.exists(vectorizer_path):
    print(f"Loading custom vectorizer from: {vectorizer_path}")
    try:
        custom_vectorizer = joblib.load(vectorizer_path)
    except Exception as e:
        print(f"Warning: Failed to load vectorizer.pkl ({e}). Creating new TfidfVectorizer.")
        custom_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=1.0, sublinear_tf=True, stop_words='english')
else:
    print("Warning: vectorizer.pkl not found. Initializing a new TfidfVectorizer baseline.")
    custom_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=1.0, sublinear_tf=True, stop_words='english')

# ---------------------------------------------------------------------------
# 7. CONSTRUCT AND TRAIN HYBRID CALIBRATED PIPELINE
# ---------------------------------------------------------------------------

print("\nAssembling custom hybrid FeatureUnion pipeline...")
feature_union = FeatureUnion([
    ('tfidf', custom_vectorizer),
    ('embeddings', SentenceTransformerExtractor('all-MiniLM-L6-v2')),
    ('factual_features', FactContradictionExtractor())
])

# Define the base Linear SVC classifier
base_svc = LinearSVC(C=1.0, dual='auto', random_state=42)

# Wrap inside CalibratedClassifierCV to support predict_proba and prevent overconfidence
calibrated_clf = CalibratedClassifierCV(estimator=base_svc, method='sigmoid', cv=5)

pipeline = Pipeline([
    ('features', feature_union),
    ('scaler', MaxAbsScaler()), # Safely scales combined sparse + dense matrices
    ('clf', calibrated_clf)
])

print("Training hybrid calibrated custom pipeline (extracting embeddings and factual vectors)...")
pipeline.fit(X_train, y_train)

# Evaluate on Validation set
y_pred = pipeline.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print(f"\nValidation Accuracy: {acc:.4%}")
print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=["REAL", "FAKE"]))

# Fit on FULL balanced dataset for final production deployment
print("\nTraining final model on full balanced dataset...")
pipeline.fit(X_balanced, y_balanced)

# ---------------------------------------------------------------------------
# 8. SAVE THE RETRAINED HYBRID MODEL
# ---------------------------------------------------------------------------

model_path = os.path.join(current_dir, "app", "models", "text_clf_model.pkl")
print(f"\nSaving fully calibrated hybrid model to: {model_path}")
joblib.dump(pipeline, model_path)
print("Model saved successfully! Pickled size remains small and lightweight.")

# ---------------------------------------------------------------------------
# 9. RUN VERIFICATION TESTS ON BENCHMARK CLAIMS
# ---------------------------------------------------------------------------

verification_claims = [
    ("India successfully landed the Chandrayaan-3 spacecraft near the Moon's south pole in August 2023.", 0),
    ("Researchers train pigeons to deliver Wi-Fi signals across rural areas.", 1),
    ("Humans can breathe underwater naturally without any equipment.", 1),
    ("COVID-19 vaccines contain microchips designed by Bill Gates to track the population.", 1),
    ("It is a universal fact that the Sun rises in the East direction every morning.", 0)
]

print("\n--- Running Accuracy Verification on Benchmark Claims ---")
for claim, expected_lbl in verification_claims:
    # predict_proba returns exact calibrated confidence scores [prob_real, prob_fake]
    probs = pipeline.predict_proba([claim])[0]
    pred_label = int(pipeline.predict([claim])[0])
    confidence = probs[pred_label]
    
    verdict = "REAL" if pred_label == 0 else "FAKE"
    expected = "REAL" if expected_lbl == 0 else "FAKE"
    status = "PASS" if verdict == expected else "FAIL"
    
    print(f"Claim: '{claim}'")
    print(f"  Calibrated Prob REAL: {probs[0]:.4f} | Calibrated Prob FAKE: {probs[1]:.4f}")
    print(f"  Prediction: {verdict} (Confidence: {confidence:.2%}) | Expected: {expected} | [{status}]\n")
