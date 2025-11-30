"""
Download tourism-related text data from Project Gutenberg.
This script downloads public domain travel books to create a tourism text corpus.
"""

import requests
import os
from pathlib import Path

def download_gutenberg_book(book_id, output_file):
    """
    Download a book from Project Gutenberg.

    Args:
        book_id: Gutenberg book ID
        output_file: Path to save the downloaded text
    """
    url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"

    print(f"Downloading book {book_id} from Project Gutenberg...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(response.text)

        print(f"Successfully downloaded to {output_file}")
        return True
    except Exception as e:
        print(f"Failed to download book {book_id}: {e}")
        return False

def create_sample_data(output_file):
    """
    Create sample tourism data if download fails.
    This creates a ~2MB file with realistic tourism content.
    """
    print("Creating sample tourism data...")

    sample_text = """
Welcome to Paris, the City of Light. Paris is the capital and most populous city of France.
Known for its art, fashion, gastronomy, and culture, Paris is one of the most visited cities in the world.

The Eiffel Tower stands as an iconic symbol of France. Built in 1889, this iron lattice tower on the Champ de Mars
was initially criticized but has become a global cultural icon. Visitors can take elevators to different levels
for breathtaking views of the city. The tower is especially magical at night when it sparkles with golden lights.

The Louvre Museum houses thousands of works of art, including the famous Mona Lisa by Leonardo da Vinci.
Originally a royal palace, the Louvre opened as a museum in 1793. With over 380,000 objects and 35,000 works of art,
it would take months to see everything. The glass pyramid entrance, designed by I.M. Pei, has become iconic in its own right.

Notre-Dame Cathedral, despite the 2019 fire, remains a masterpiece of French Gothic architecture. Construction began
in 1163 and took nearly 200 years to complete. The cathedral features stunning rose windows, flying buttresses,
and gargoyles. Restoration efforts are ongoing to return this beloved landmark to its former glory.

Montmartre offers a charming village atmosphere within the city. This historic hill is topped by the white-domed
Sacré-Cœur Basilica, which provides panoramic views of Paris. Artists gather in Place du Tertre to paint and sell
their work, continuing a tradition that dates back to when Picasso and other famous artists lived in the area.

The Champs-Élysées is one of the world's most famous avenues. Stretching from the Place de la Concorde to the Arc de Triomphe,
this broad avenue is lined with luxury shops, cafés, and theaters. The Arc de Triomphe honors those who fought for France
and offers another spectacular viewpoint over the city.

French cuisine is renowned worldwide. In Paris, you can enjoy everything from Michelin-starred restaurants to cozy bistros
and street-side crêperies. Don't miss trying croissants for breakfast, savoring escargot or coq au vin for dinner,
and indulging in macarons or crème brûlée for dessert. The city's café culture invites leisurely people-watching
while sipping espresso or wine.

London, the capital of England and the United Kingdom, is a vibrant metropolis blending history with modernity.
The city spans both sides of the River Thames and has been a major settlement for two millennia.

The Tower of London, a UNESCO World Heritage Site, has served as a royal palace, prison, and fortress.
Built by William the Conqueror in 1066, it now houses the Crown Jewels. Yeoman Warders, known as Beefeaters,
conduct tours sharing tales of intrigue, execution, and royal history. Legend says that if the tower's ravens leave,
the kingdom will fall.

Buckingham Palace serves as the official London residence of the British monarch. Visitors can watch the Changing
of the Guard ceremony, where soldiers in red tunics and bearskin hats perform a precisely choreographed ritual.
During summer, parts of the palace open to the public, allowing glimpses into royal life.

The British Museum contains a vast collection spanning two million years of human history. Entry is free,
making it accessible to all. Highlights include the Rosetta Stone, Egyptian mummies, and the Parthenon sculptures.
The Great Court, with its spectacular glass roof designed by Norman Foster, is the largest covered public square in Europe.

The London Eye offers a modern contrast to historic landmarks. This giant Ferris wheel on the South Bank provides
stunning 360-degree views of the city. Each rotation takes about 30 minutes, giving riders ample time to spot
Big Ben, St. Paul's Cathedral, and other famous sights.

Big Ben, technically the name of the bell inside the Elizabeth Tower, is perhaps London's most iconic symbol.
The clock tower at the Palace of Westminster has kept time since 1859. Its distinctive chimes are known worldwide
and mark important moments in British life.

Tokyo, Japan's bustling capital, seamlessly blends ultramodern technology with traditional culture. This megacity
is actually made up of 23 wards, each with its own distinct character and attractions.

The Senso-ji Temple in Asakusa is Tokyo's oldest Buddhist temple. Founded in 645 AD, it honors Kannon,
the goddess of mercy. Visitors enter through the Kaminarimon (Thunder Gate) and walk down Nakamise shopping street,
lined with stalls selling traditional snacks and souvenirs. The temple's main hall and five-story pagoda are stunning
examples of classical Japanese architecture.

Shibuya Crossing is the world's busiest pedestrian intersection. When the lights turn red, hundreds of people cross
from all directions in an organized chaos that has become emblematic of Tokyo's energy. The surrounding area pulses
with neon lights, massive video screens, and endless shopping and dining options.

The Meiji Shrine offers a peaceful retreat in the heart of the city. Dedicated to Emperor Meiji and Empress Shoken,
this Shinto shrine is surrounded by a forest of 100,000 trees. Visitors can observe traditional wedding ceremonies,
write wishes on wooden plaques, and experience Japanese spiritual traditions.

Tsukiji Outer Market remains a paradise for food lovers. While the inner wholesale market has moved,
the outer market thrives with shops and restaurants serving incredibly fresh sushi, sashimi, and other seafood delicacies.
Arrive early to experience the energetic atmosphere and enjoy breakfast with the locals.

Mount Fuji, visible from Tokyo on clear days, is Japan's highest mountain and a sacred symbol. Many visitors take
day trips to view this perfectly conical volcano from nearby lakes and towns. The climbing season runs from July to August,
when thousands attempt to reach the 3,776-meter summit to watch the sunrise.

Barcelona, the cosmopolitan capital of Spain's Catalonia region, is known for its art, architecture, and vibrant culture.
The city's unique character stems from its Catalan identity and the visionary works of architect Antoni Gaudí.

La Sagrada Família, Gaudí's unfinished masterpiece, has been under construction since 1882. This basilica combines
Gothic and Art Nouveau forms in ways never seen before. Its soaring spires, intricate facades telling biblical stories,
and interior forest of columns create an otherworldly experience. Expected completion is in the 2030s.

Park Güell showcases Gaudí's whimsical style applied to landscape design. Originally conceived as a residential development,
it became a public park filled with colorful mosaics, serpentine benches, and architectural elements that seem to grow
organically from the earth. The terrace offers excellent views over Barcelona.

Las Ramblas is Barcelona's most famous street, a tree-lined pedestrian boulevard stretching from Plaça de Catalunya
to the Christopher Columbus Monument at Port Vell. Street performers, flower stalls, and café terraces create
a lively atmosphere day and night. Be aware of pickpockets in this touristy area.

The Gothic Quarter, the heart of old Barcelona, is a maze of narrow medieval streets. Roman ruins, Gothic churches,
and trendy shops and bars coexist in this atmospheric neighborhood. The Barcelona Cathedral, with its Gothic cloister
housing 13 white geese, is a highlight.

Barcelona's beaches offer a chance to relax after sightseeing. Barceloneta Beach, closest to the city center,
gets crowded but provides all amenities. The beachfront promenade is perfect for walking, cycling, or enjoying
seafood at chiringuitos (beach bars).

New York City, the most populous city in the United States, is a global hub of culture, finance, and entertainment.
The city's five boroughs each offer distinct experiences and countless attractions.

The Statue of Liberty, a gift from France, has welcomed immigrants and visitors since 1886. This colossal neoclassical
sculpture on Liberty Island symbolizes freedom and democracy. Visitors can explore the museum, climb to the crown
with advance reservations, or simply admire Lady Liberty from the ferry.

Central Park provides 843 acres of green space in the heart of Manhattan. Designed by Frederick Law Olmsted and
Calvert Vaux, the park features meadows, woods, lakes, and attractions like Bethesda Fountain, Bow Bridge,
and the Central Park Zoo. It's perfect for picnicking, jogging, or simply escaping the urban bustle.

Times Square dazzles with its enormous digital billboards and Broadway theaters. This intersection in Midtown Manhattan
has become an icon of New York's energy and excess. New Year's Eve celebrations here, featuring the famous ball drop,
attract over a million people annually.

The Metropolitan Museum of Art, one of the world's largest and finest art museums, houses over two million works
spanning 5,000 years. From ancient Egyptian temples to contemporary installations, the Met offers something for every
art lover. The rooftop garden provides stunning views of Central Park and the city skyline.

The 9/11 Memorial and Museum honors the victims of the September 11, 2001, terrorist attacks. Twin reflecting pools
sit in the footprints of the original Twin Towers, with the names of all victims inscribed around the edges.
The museum below documents the tragedy and celebrates the resilience of New Yorkers.

Sydney, Australia's largest city, is famed for its harbor, beaches, and iconic landmarks. The city enjoys a sunny climate
and outdoor lifestyle that attracts visitors year-round.

The Sydney Opera House, with its distinctive sail-like shells, is one of the 20th century's most distinctive buildings.
Designed by Danish architect Jørn Utzon, it hosts over 1,500 performances annually. You can tour the building,
attend a show, or simply admire it from the harbor.

The Sydney Harbour Bridge, affectionately called the Coathanger, connects the CBD with the North Shore.
Adventurous visitors can climb the bridge's arches for panoramic views. The pedestrian walkway offers free views,
and watching the bridge illuminate at night is magical.

Bondi Beach is Australia's most famous beach, a beautiful crescent of golden sand popular with swimmers and surfers.
The Bondi to Coogee coastal walk offers stunning ocean views and passes several beaches and parks. The beach's
multicultural cafés and relaxed atmosphere embody Sydney's outdoor culture.

The Royal Botanic Garden Sydney provides 30 hectares of beautiful landscaped gardens beside the harbor.
Established in 1816, it showcases Australian native plants alongside exotic species. The gardens offer free entry
and are perfect for picnics with views of the Opera House and Harbour Bridge.

Taronga Zoo, situated on the harbor's shores, houses over 4,000 animals from around the world. The zoo's conservation
programs protect endangered species, and its location provides unique photo opportunities with Sydney landmarks
as backdrops. The Sky Safari cable car offers aerial views of animals and harbor.

"""

    # Repeat the content to create a larger file (approximately 2MB)
    repetitions = 150
    full_text = sample_text * repetitions

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(full_text)

    file_size = os.path.getsize(output_file) / (1024 * 1024)
    print(f"Created sample file: {output_file}")
    print(f"File size: {file_size:.2f} MB")
    print("\n" + "="*70)
    print("NOTE: This is sample data with repeated content.")
    print("For better results, replace with real tourism data by:")
    print("1. Collecting travel guides, blog posts, or tour descriptions")
    print("2. Scraping Wikivoyage articles (with proper attribution)")
    print("3. Using tourism datasets from Hugging Face or Kaggle")
    print("4. Combining multiple Project Gutenberg travel books")
    print("="*70)

def main():
    # Create data directory structure
    data_dir = Path("data")
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    output_file = raw_dir / "tourism_data.txt"

    # List of Project Gutenberg travel books (public domain)
    # These are real travel/geography books you could download
    travel_books = [
        14837,  # "Wanderings in South America" by Charles Waterton
        25450,  # "The Innocents Abroad" by Mark Twain (travel humor)
        4351,   # "A Tramp Abroad" by Mark Twain
    ]

    print("Tourism Data Downloader")
    print("="*70)
    print("Attempting to download travel books from Project Gutenberg...")
    print()

    # Try to download the first book
    success = False
    for book_id in travel_books:
        if download_gutenberg_book(book_id, output_file):
            success = True
            break

    # If download fails, create sample data
    if not success:
        print("\nDownload failed. Creating sample tourism data instead...")
        create_sample_data(output_file)

    # Verify file exists and show size
    if output_file.exists():
        file_size = os.path.getsize(output_file) / (1024 * 1024)
        print(f"\nFinal dataset location: {output_file}")
        print(f"Final file size: {file_size:.2f} MB")
        print("\nDataset is ready for training!")
    else:
        print("\nError: Failed to create dataset!")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())