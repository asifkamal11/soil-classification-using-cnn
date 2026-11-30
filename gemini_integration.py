"""
Google Gemini API Integration for Crop Recommendations

This module provides AI-powered crop suggestions based on classified soil type.
"""

import os
from typing import Dict, Optional
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# Soil characteristics database for Indian soils
SOIL_CHARACTERISTICS = {
    "black_soil": {
        "common_name": "Black Soil (Regur Soil)",
        "properties": "High clay content, excellent moisture retention, rich in lime, iron, magnesium, and aluminum. Self-ploughing due to expansion when wet.",
        "ph_range": "7.2-8.5 (slightly alkaline to alkaline)",
        "texture": "Fine-textured, clayey",
        "color": "Deep black to grey",
        "regions": "Maharashtra, Madhya Pradesh, Gujarat, Karnataka, Andhra Pradesh",
        "best_crops": ["Cotton", "Wheat", "Sugarcane", "Jowar (Sorghum)", "Linseed", "Sunflower", "Millets"],
        "avoid_crops": ["Tea", "Coffee", "Cashew (require acidic soil)"],
        "advantages": "High water retention, rich in nutrients, suitable for dry farming",
        "challenges": "Difficult to till when dry, poor drainage"
    },
    "alluvial_soil": {
        "common_name": "Alluvial Soil",
        "properties": "Highly fertile, well-drained, rich in potash but deficient in phosphorus. Contains sand, silt, and clay deposits from rivers.",
        "ph_range": "6.0-7.5 (neutral)",
        "texture": "Loamy to sandy loam",
        "color": "Light grey to ash grey",
        "regions": "Indo-Gangetic plains, river valleys, deltas (Punjab, Haryana, UP, Bihar, West Bengal)",
        "best_crops": ["Rice", "Wheat", "Maize", "Sugarcane", "Pulses", "Oilseeds", "Jute", "Vegetables"],
        "avoid_crops": ["Crops requiring very acidic conditions"],
        "advantages": "Extremely fertile, suitable for intensive agriculture, responds well to irrigation",
        "challenges": "May need phosphorus supplementation"
    },
    "laterite_soil": {
        "common_name": "Laterite Soil",
        "properties": "Rich in iron oxide and aluminum, poor in nitrogen, potash, and organic matter. Develops in areas with high temperature and heavy rainfall.",
        "ph_range": "5.0-6.5 (acidic)",
        "texture": "Clayey to gravelly",
        "color": "Reddish to rust color (due to iron oxide)",
        "regions": "Kerala, Karnataka, Tamil Nadu, Maharashtra (Western Ghats), Odisha, Assam",
        "best_crops": ["Tea", "Coffee", "Cashew", "Rubber", "Coconut", "Arecanut", "Tapioca"],
        "avoid_crops": ["Cereals like wheat (require neutral to alkaline soil)", "Cotton"],
        "advantages": "Good for plantation crops, well-drained",
        "challenges": "Low natural fertility, requires heavy fertilization, acidic nature"
    },
    "other_soil": {
        "common_name": "Other Soil Types",
        "properties": "Variable composition - may include red soil, desert soil, mountain soil, or peaty soil",
        "ph_range": "Variable (4.0-9.0 depending on type)",
        "texture": "Variable",
        "color": "Variable",
        "regions": "Various regions across India",
        "best_crops": ["Consult local agricultural extension office", "Groundnut", "Millets", "Pulses"],
        "avoid_crops": ["Depends on specific soil composition"],
        "advantages": "Varies by soil subtype",
        "challenges": "Requires soil testing for specific recommendations"
    }
}


class GeminiSoilAdvisor:
    """Provides AI-powered crop recommendations using Google Gemini API."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Gemini API client.

        Args:
            api_key: Google Gemini API key (if None, reads from GEMINI_API_KEY env var)
        """
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')

        if not self.api_key:
            raise ValueError("Gemini API key not found. Set GEMINI_API_KEY environment variable.")

        # Configure Gemini
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-pro')

    def get_soil_info(self, soil_type: str) -> Dict:
        """
        Get static information about a soil type.

        Args:
            soil_type: Type of soil (black_soil, alluvial_soil, laterite_soil, other_soil)

        Returns:
            Dictionary with soil characteristics
        """
        return SOIL_CHARACTERISTICS.get(soil_type.lower(), SOIL_CHARACTERISTICS['other_soil'])

    def generate_crop_recommendations(
        self,
        soil_type: str,
        region: Optional[str] = None,
        season: Optional[str] = None,
        farm_size: Optional[str] = None
    ) -> str:
        """
        Generate comprehensive crop recommendations using Gemini AI.

        Args:
            soil_type: Classified soil type
            region: Geographic region (optional)
            season: Current season (optional)
            farm_size: Size of farm in acres (optional)

        Returns:
            AI-generated crop recommendations as formatted text
        """
        soil_info = self.get_soil_info(soil_type)

        # Build context-rich prompt
        prompt = f"""You are an expert agricultural advisor specializing in Indian farming practices.

**Soil Analysis Results:**
- Soil Type: {soil_info['common_name']}
- Properties: {soil_info['properties']}
- pH Range: {soil_info['ph_range']}
- Texture: {soil_info['texture']}
- Common Regions: {soil_info['regions']}

**Known Best Crops for this Soil:** {', '.join(soil_info['best_crops'])}
**Crops to Avoid:** {', '.join(soil_info['avoid_crops'])}

**Additional Context:**
- Region: {region or 'Not specified'}
- Season: {season or 'Not specified'}
- Farm Size: {farm_size or 'Not specified'}

Please provide:
1. **Top 5 Recommended Crops** with brief rationale for each
2. **Soil Fertility Improvement Tips** specific to this soil type
3. **Irrigation Recommendations**
4. **Fertilizer Suggestions** (N-P-K ratios and organic alternatives)
5. **Crop Rotation Strategy** to maintain soil health
6. **Common Challenges** and mitigation strategies for this soil
7. **Expected Yield Range** for major crops

Format your response in clear sections with bullet points. Focus on practical, actionable advice for Indian farmers."""

        try:
            # Generate response using Gemini
            response = self.model.generate_content(prompt)
            return response.text

        except Exception as e:
            # Fallback to static recommendations if API fails
            print(f"Gemini API error: {e}")
            return self._get_fallback_recommendations(soil_type)

    def _get_fallback_recommendations(self, soil_type: str) -> str:
        """
        Provide static recommendations if Gemini API is unavailable.

        Args:
            soil_type: Type of soil

        Returns:
            Static recommendations as formatted text
        """
        soil_info = self.get_soil_info(soil_type)

        fallback = f"""# Crop Recommendations for {soil_info['common_name']}

## Soil Characteristics
- **pH Range:** {soil_info['ph_range']}
- **Texture:** {soil_info['texture']}
- **Properties:** {soil_info['properties']}

## Recommended Crops
{chr(10).join(f'- **{crop}**' for crop in soil_info['best_crops'])}

## Crops to Avoid
{chr(10).join(f'- {crop}' for crop in soil_info['avoid_crops'])}

## General Tips
- **Advantages:** {soil_info['advantages']}
- **Challenges:** {soil_info['challenges']}

## Irrigation
- Adjust based on soil water retention capacity
- For high clay content: Reduce frequency, increase amount
- For sandy soils: Increase frequency, reduce amount

## Soil Health
- Regular soil testing every 2-3 years
- Crop rotation to prevent nutrient depletion
- Use organic matter to improve soil structure

*Note: This is a static recommendation. For AI-powered personalized advice, ensure Gemini API is configured.*
"""
        return fallback

    def get_quick_summary(self, soil_type: str) -> str:
        """
        Get a brief one-line summary for quick display.

        Args:
            soil_type: Type of soil

        Returns:
            Brief summary string
        """
        soil_info = self.get_soil_info(soil_type)
        top_crops = ', '.join(soil_info['best_crops'][:3])
        return f"Best for: {top_crops}. pH: {soil_info['ph_range']}"


def test_gemini_integration():
    """Test function for Gemini integration."""
    print("=== Testing Gemini Integration ===\n")

    try:
        advisor = GeminiSoilAdvisor()

        # Test with black soil
        print("Testing with Black Soil:")
        print("-" * 50)

        soil_info = advisor.get_soil_info('black_soil')
        print(f"Soil Type: {soil_info['common_name']}")
        print(f"Quick Summary: {advisor.get_quick_summary('black_soil')}")

        print("\nGenerating AI recommendations...")
        recommendations = advisor.generate_crop_recommendations(
            soil_type='black_soil',
            region='Maharashtra',
            season='Kharif'
        )
        print(recommendations)

        print("\n✓ Gemini integration working!")

    except ValueError as e:
        print(f"⚠️  {e}")
        print("\nTo use Gemini API:")
        print("1. Get API key from: https://makersuite.google.com/app/apikey")
        print("2. Add to .env file: GEMINI_API_KEY=your_key_here")

        print("\nTesting fallback mode...")
        # Test with mock API (will use fallback)
        try:
            advisor_fallback = GeminiSoilAdvisor(api_key='dummy_key_for_testing')
            fallback_result = advisor_fallback._get_fallback_recommendations('alluvial_soil')
            print(fallback_result)
        except:
            pass

    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    test_gemini_integration()
