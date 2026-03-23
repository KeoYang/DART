"""
Gaode (高德地图) API tools.

This module provides tools for interacting with
Gaode Maps API for location services.
"""

from typing import Any, Dict, Optional, List
from agent_sdk.tools.builtin.base import APITool, BuiltinTool
from agent_sdk.tools.base import ToolConfig
import requests
from openai import OpenAI
from duckduckgo_async_search import top_n_result
import re
import json

USER_PROMPT="""# 用户输入信息：
{query}

# 根据用户输入查询到的网络信息
{search_docs}

# 任务
1. 根据用户输入信息，获取用户输入地名的标准名称
2. 查询到的网络信息，可能有多个不同的标准地名，不同地名用逗号分隔
3. 输出格式必须为JSON，如下:
{{
 "standard_name": [x1, x2, x3, ...]  # 每个地名用逗号分隔
}}
"""

class LLMClient:
    def __init__(self, base_url="", api_key="", model=""):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def _extract_json_from_llm_output(self, text: str) -> Optional[List[str]]:
        text = text.strip()
        json_match = re.search(r"```(?:json)?\s*({.*?})\s*```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        brace_match = re.search(r"({.*})", text, re.DOTALL)
        if brace_match:
            try:
                return json.loads(brace_match.group(1))
            except json.JSONDecodeError:
                pass
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None


    def request_completion(
        self,
        query: str,
        search_docs: str,
        temperature: float = 0,
        max_tokens: int = 16380,
        max_retries: int = 3,
    ) -> Optional[List[str]]:
        if not query:
            raise ValueError("Messages cannot be empty.")

        for attempt in range(max_retries):

            try:
                messages = [
                    {"role": "system", "content": "你精通地方别名与标准名，可以根据地方别名找出对应的标准名称"},
                    {"role": "user", "content": USER_PROMPT.format(query=query, search_docs=search_docs)}
                ]
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                raw_content = response.choices[0].message.content or ""
                parsed = self._extract_json_from_llm_output(raw_content)
                if parsed is None:
                    raise ValueError("Failed to extract valid JSON from LLM output.")

                return parsed
            except Exception as e:
                print(e)
        return None


class GetCityCodeTool(BuiltinTool):
    """
    Tool for getting city code from city name.

    This tool retrieves the city code (e.g., "010" for Beijing)
    which is needed for various geographic operations.
    """

    def __init__(self, city_code_map: Optional[Dict[str, str]] = None):
        """
        Initialize city code tool.

        Args:
            city_code_map: Optional mapping from city names to codes
        """
        self.city_code_map = city_code_map or self._get_default_city_code_map()
        self._config = ToolConfig(
            name="get_city_code",
            description="Get the city code for a given city name",
            required_inputs={"city_name": str},
            optional_inputs={},
            outputs={"city_code": str},
            metadata={"category": "geo"}
        )

    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config

    def execute(
            self,
            inputs: Dict[str, Any],
            memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Get city code for city name.

        Args:
            inputs: Dictionary with 'city_name' key
            memory: Current memory state

        Returns:
            Dictionary with 'city_code' key
        """
        city_name = inputs.get("city_name", "")

        # Normalize city name
        normalized_name = city_name.strip()

        # Look up city code
        city_code = self.city_code_map.get(normalized_name)

        if not city_code:
            # Try fuzzy matching (simple implementation)
            for name, code in self.city_code_map.items():
                if normalized_name in name or name in normalized_name:
                    city_code = code
                    break

        if not city_code:
            # Default to unknown code
            city_code = "UNKNOWN"

        return {"city_code": city_code}

    def _get_default_city_code_map(self) -> Dict[str, str]:
        """Get default city code mapping."""
        return {
            "北京": "010",
            "上海": "021",
            "广州": "020",
            "深圳": "0755",
            "天津": "022",
            "重庆": "023",
            "成都": "028",
            "武汉": "027",
            "南京": "025",
            "杭州": "0571",
            "西安": "029"
        }


class GetCityAdCodeTool(BuiltinTool):
    """
    Tool for getting city adcode from city name.

    This tool retrieves the city adcode (e.g., "110000" for Beijing)
    which is needed for various geographic operations.
    """

    def __init__(self, city_adcode_map: Optional[Dict[str, str]] = None):
        """
        Initialize city code tool.

        Args:
            city_code_map: Optional mapping from city names to codes
        """
        self.city_adcode_map = city_adcode_map or self._get_default_city_adcode_map()
        self._config = ToolConfig(
            name="get_city_adcode",
            description="Get the city adcode for a given city name",
            required_inputs={"city_name": str},
            optional_inputs={},
            outputs={"city_adcode": str},
            metadata={"category": "geo"}
        )

    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config

    def execute(
            self,
            inputs: Dict[str, Any],
            memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Get city code for city name.

        Args:
            inputs: Dictionary with 'city_name' key
            memory: Current memory state

        Returns:
            Dictionary with 'city_code' key
        """
        city_name = inputs.get("city_name", "")

        # Normalize city name
        normalized_name = city_name.strip()

        # Look up city code
        city_adcode = self.city_adcode_map.get(normalized_name)

        if not city_adcode:
            # Try fuzzy matching (simple implementation)
            for name, adcode in self.city_adcode_map.items():
                if normalized_name in name or name in normalized_name:
                    city_code = adcode
                    break

        if not city_adcode:
            # Default to unknown code
            city_adcode = "UNKNOWN"

        return {"city_adcode": city_adcode}

    def _get_default_city_adcode_map(self) -> Dict[str, str]:
        """Get default city adcode mapping."""
        return {
            "北京": "110000",
            "上海": "310000",
            "广州": "440100",
            "深圳": "440300",
            "天津": "120000",
            "重庆": "500000",
            "成都": "510100",
            "武汉": "420100",
            "南京": "320100",
            "杭州": "330100",
            "西安": "610100"
        }


class GaodeGeocodeTool(APITool):
    """
    Tool for geocoding with Gaode API.
    
    Converts addresses to coordinates using Gaode Maps.

    根据名称地址搜索，返回经纬度坐标
    """

    def __init__(self, api_key: str):
        """
        Initialize Gaode geocoding tool.
        
        Args:
            api_key: Gaode API key
        """
        super().__init__(api_key=api_key, api_base="https://restapi.amap.com")
        self._config = ToolConfig(
            name="gaode_geocode",
            description="Convert address to coordinates using Gaode Maps API",
            required_inputs={"address": str, "city": str},
            optional_inputs={"output": str},  # json or xml
            outputs={"poi_candidates": list, "poi_count": int},
            metadata={"category": "api", "provider": "gaode"}
        )

    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config

    def execute(
            self,
            inputs: Dict[str, Any],
            memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Geocode address using Gaode API.
        
        Args:
            inputs: Dictionary with address and city
            memory: Current memory state
            
        Returns:
            Dictionary with coordinates and address info
        """
        address = inputs.get("address", "")
        city = inputs.get("city", "")
        output = inputs.get("output", "json")

        # In a real implementation, this would call Gaode API:
        url = f"{self.api_base}/v3/geocode/geo"
        params = {
            "key": self.api_key,
            "address": address,
            "city": city,
            "output": output
        }
        response = requests.get(url, params=params)
        data = response.json()

        count = data.get("count", 1)
        geocodes = data.get("geocodes", [])
        searched_geocodes = []
        for geocode in geocodes:
            formatted_address = geocode.get('formatted_address')
            citycode = geocode.get('citycode')
            location = geocode.get('location')

            searched_geocodes.append({
                "location": location,
                "formatted_address": formatted_address,
                "level": "准确",
                "citycode": citycode
            })

        return {'poi_count': count,
                'poi_candidates': searched_geocodes}


class GaodePOISearchTool(APITool):
    """
    Tool for POI search with Gaode API.
    
    Searches for points of interest using Gaode Maps.
    """

    def __init__(self, api_key: str):
        """
        Initialize Gaode POI search tool.
        根据关键词搜索兴趣点，返回兴趣点经纬度坐标
        Args:
            api_key: Gaode API key
        """
        super().__init__(api_key=api_key, api_base="https://restapi.amap.com")
        self._config = ToolConfig(
            name="gaode_poi_search",
            description="Search for Points of Interest using Gaode Maps API",
            required_inputs={"keywords": str, "city": str},
            optional_inputs={
                "city_limit": bool,
                "children": int,
                "page": int,
                "offset": int
            },
            outputs={
                "pois": list,
                "count": int
            },
            metadata={"category": "api", "provider": "gaode"}
        )

    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config

    def execute(
            self,
            inputs: Dict[str, Any],
            memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Search POIs using Gaode API.
        
        Args:
            inputs: Dictionary with search parameters
            memory: Current memory state
            
        Returns:
            Dictionary with POI results
        """
        keywords = inputs.get("keywords", "")
        city = inputs.get("city", '028')
        city_limit = inputs.get("city_limit", True)
        children = inputs.get("children", 1)
        page = inputs.get("page", 1)
        offset = inputs.get("offset", 20)

        # In a real implementation, this would call Gaode API:
        url = f"{self.api_base}/v5/place/text"
        params = {
            "key": self.api_key,
            "keywords": keywords,
            "city": city,
            "citylimit": "true" if city_limit else "false",
            "children": str(children),
            "page": str(page),
            "offset": str(offset)
        }
        response = requests.get(url, params=params)
        data = response.json()
        if data.get("status", "0") != "1":
            return {}

        pois_list = data.get('pois', [])
        searched_pois = []
        for id, poi in enumerate(pois_list):
            searched_pois.append(
                {
                    "id": f"poi_{id}",
                    "name": f"{poi.get('name')} - 结果{id + 1}",
                    "type": poi.get("type"),
                    "address": f"{poi.get('cityname')} {poi.get('adname')}{poi.get('address')}",
                    "location": poi.get('location')
                }
            )

        return {
            "pois": searched_pois,
            "count": len(searched_pois)
        }


class GaodeRoutePlanTool(APITool):
    """
    Tool for route planning with Gaode API.
    根据起始点、途径点、终点经纬度坐标做路径规划与导航

    Plans routes between locations using Gaode Maps.
    """

    def __init__(self, api_key: str):
        """
        Initialize Gaode route planning tool.
        
        Args:
            api_key: Gaode API key
        """
        super().__init__(api_key=api_key, api_base="https://restapi.amap.com")
        self._config = ToolConfig(
            name="gaode_route_plan",
            description="Plan routes between locations using Gaode Maps API",
            required_inputs={
                "origin": str,  # "longitude,latitude" or address
                "destination": str
            },
            optional_inputs={
                "strategy": int,  # 0: speed, 1: cost, 2: distance
                "waypoints": str
            },
            outputs={
                "route": List[Dict[str, Any]],
                "distance": int,  # meters
                "duration": int,  # seconds
            },
            metadata={"category": "api", "provider": "gaode"}
        )

    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config

    def execute(
            self,
            inputs: Dict[str, Any],
            memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Plan route using Gaode API.
        
        Args:
            inputs: Dictionary with route parameters
            memory: Current memory state
            
        Returns:
            Dictionary with route information
        """
        origin = inputs.get("origin", "")
        destination = inputs.get("destination", "")
        strategy = inputs.get("strategy", 0)
        waypoints = inputs.get("waypoints", "")

        # In a real implementation, this would call Gaode API:
        url = f"{self.api_base}/v3/direction/driving"
        params = {
            "key": self.api_key,
            "origin": origin,
            "destination": destination,
            "strategy": str(strategy)
        }
        if waypoints:
            params["waypoints"] = waypoints

        response = requests.get(url, params=params)
        data = response.json()

        # Assuming there is only one returned result
        steps = data.get("route", {}).get("paths", [])[0]
        route = []
        distance = steps['distance']
        duration = steps['duration']
        for step in steps['steps']:

            route.append(
                        {
                            "instruction": step['instruction'],
                            "distance": step['distance'],
                            "duration": step['duration'],
                            "action": step['action'] if step['action'] else step['assistant_action']
                        }
            )

        return {
            "route": route,
            "distance": distance,
            "duration": duration,
            "strategy": strategy
        }


class GetWeatherTool(APITool):
    """
    Tool for getting weather information.

    This tool provides weather details of city
    """

    def __init__(self, api_key: str):
        """Initialize route details tool."""
        super().__init__(api_key=api_key, api_base="https://restapi.amap.com")
        self._config = ToolConfig(
            name="get_weather_details",
            description="Get detailed weather about the city",
            required_inputs={"city_adcode": str},
            optional_inputs={"extensions": "base"},
            outputs={
                "city": str,
                "weatherInfo": Dict[str, Any]
            },
            metadata={"category": "weather"}
        )

    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config

    def execute(
            self,
            inputs: Dict[str, Any],
            memory: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Get detailed route information.

        Args:
            inputs: Dictionary with city_adcode
            memory: Current memory state

        Returns:
            Dictionary with weather details
        """
        adcode = inputs.get("city_adcode", "")
        extensions = inputs.get("extensions", "base")

        url = f"{self.api_base}/v3/weather/weatherInfo"
        params = {
            "key": self.api_key,
            "city": adcode,
            "extensions": extensions
        }

        response = requests.get(url, params=params)
        data = response.json()
        count = data.get('count', 0)
        if not count:
            return {}
        weather = data.get("lives", [])[0]

        details = {
            "weather": weather.get("weather"),
            "temperature": weather.get("temperature"),
            "winddirection": weather.get("winddirection"),
            "windpower": weather.get("windpower")
        }

        return {
            "weatherInfo": details,
            "city": weather.get("city")
        }


class AliasConfirmTool(APITool):
    """
    Tool for Searching for standard names based on local aliases

    This tool provides standard names of place/address
    """
    def __init__(self, api_key: str):
        """Initialize route details tool."""
        super().__init__(api_key=api_key)
        self._config = ToolConfig(
            name="get_standard_name",
            description="Get standard name of alias",
            required_inputs={"query": str},
            outputs={
                "standard_name": List[str]
            },
            metadata={"category": "alias Confirm"}
        )

    @property
    def config(self) -> ToolConfig:
        """Get tool configuration."""
        return self._config

    def search_duck(self, query) -> str:
        """Search query by duckduckgo"""
        import asyncio
        
        async def search(query):
            items = await top_n_result(query, n=5)
            return "\n".join([f"{item.title}。{item.snippet}" for item in items])
        
        # Execute the async function and return the result
        result = asyncio.run(search(query))
        return result

    def confirm_address(self, texts, query):
        """调用大模型，根据search_duck 获取的网络信息，判断别名的标准名称"""
        l = LLMClient(base_url="https://localhost/api/v3/",
                      api_key="test_faf",
                      model="doubao-1-5-pro")

        standard_name = l.request_completion(query=query,
                             search_docs=texts)

        return standard_name

    def execute(
            self,
            inputs: Dict[str, Any],
            memory: Dict[str, Any]
    ) -> List[str]:
        """
        Get standard name of query.

        Args:
            inputs: Dictionary with query
            memory: Current memory state

        Returns:
            Dictionary with standard name
        """
        query = inputs.get("query", "")

        searched_docs = self.search_duck(query)

        standard_name = self.confirm_address(searched_docs, query)
        return standard_name
