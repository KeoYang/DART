"""
Prometheus Exporter - Metrics HTTP Endpoint (Phase 1).

This module provides an HTTP endpoint for Prometheus metrics scraping.
It integrates with the lightweight MetricsRegistry to expose metrics.

Key features:
- HTTP endpoint for Prometheus scraping
- Integration with MetricsRegistry
- Lightweight implementation (no storage)
- Graceful shutdown

Architecture (MERGED-STEPS-GLM-FINAL.md):
    P1-18 lightweight observability
    - Memory counting + Prometheus Endpoint
    - Zero storage overhead

Example:
    >>> registry = MetricsRegistry.get_instance()
    >>> exporter = PrometheusExporter(registry, port=9090)
    >>> await exporter.start()
    >>> 
    >>> # Access metrics at http://localhost:9090/metrics
    >>> await exporter.stop()
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

try:
    from aiohttp import web
    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    logging.warning(
        "aiohttp not installed. PrometheusExporter requires aiohttp. "
        "Install with: pip install aiohttp"
    )

from .metrics import MetricsRegistry

logger = logging.getLogger("agent_sdk.prometheus_exporter")


class PrometheusExporter:
    """
    Prometheus exporter (lightweight).
    
    Provides HTTP endpoint for Prometheus metrics scraping.
    Only provides HTTP Endpoint, does not store data.
    
    Key features:
    - HTTP endpoint (/metrics)
    - Integration with MetricsRegistry
    - Lightweight (no storage)
    - Graceful shutdown
    
    Example:
        >>> registry = MetricsRegistry.get_instance()
        >>> exporter = PrometheusExporter(registry, port=9090)
        >>> await exporter.start()
        >>> 
        >>> # Access metrics at http://localhost:9090/metrics
        >>> await exporter.stop()
    """
    
    def __init__(
        self,
        registry: MetricsRegistry,
        port: int = 9090,
        host: str = "localhost"
    ):
        """
        Initialize Prometheus exporter.
        
        Args:
            registry: MetricsRegistry instance
            port: HTTP server port (default: 9090)
            host: HTTP server host (default: "localhost")
        """
        if not AIOHTTP_AVAILABLE:
            raise ImportError(
                "aiohttp is required for PrometheusExporter. "
                "Install with: pip install aiohttp"
            )
        
        self.registry = registry
        self.port = port
        self.host = host
        self.app = web.Application()
        self.app.router.add_get('/metrics', self.metrics_handler)
        self.app.router.add_get('/health', self.health_handler)
        self.runner: Optional[web.AppRunner] = None
        self._started = False
        
        logger.info(f"Initialized PrometheusExporter on {host}:{port}")
    
    async def metrics_handler(self, request: web.Request) -> web.Response:
        """
        Prometheus metrics endpoint.
        
        Args:
            request: HTTP request
            
        Returns:
            Prometheus format metrics
        """
        try:
            metrics = self.registry.to_prometheus()
            return web.Response(
                text=metrics,
                content_type='text/plain; version=0.0.4',
                charset='utf-8'
            )
        except Exception as e:
            logger.error(f"Error generating metrics: {e}", exc_info=True)
            return web.Response(
                text=f"Error: {str(e)}",
                status=500,
                content_type='text/plain'
            )
    
    async def health_handler(self, request: web.Request) -> web.Response:
        """
        Health check endpoint.
        
        Args:
            request: HTTP request
            
        Returns:
            Health status
        """
        return web.Response(
            text="OK",
            content_type='text/plain'
        )
    
    async def start(self):
        """
        Start HTTP server.
        
        Raises:
            RuntimeError: If already started
        """
        if self._started:
            raise RuntimeError("PrometheusExporter already started")
        
        try:
            self.runner = web.AppRunner(self.app)
            await self.runner.setup()
            
            site = web.TCPSite(self.runner, self.host, self.port)
            await site.start()
            
            self._started = True
            logger.info(
                f"Prometheus exporter started on "
                f"http://{self.host}:{self.port}/metrics"
            )
            
        except Exception as e:
            logger.error(f"Failed to start Prometheus exporter: {e}", exc_info=True)
            raise
    
    async def stop(self):
        """
        Stop HTTP server.
        
        Gracefully shuts down the HTTP server.
        """
        if not self._started:
            logger.warning("PrometheusExporter not started")
            return
        
        try:
            if self.runner:
                await self.runner.cleanup()
                logger.info("Prometheus exporter stopped")
            
            self._started = False
            
        except Exception as e:
            logger.error(f"Error stopping Prometheus exporter: {e}", exc_info=True)
    
    def is_started(self) -> bool:
        """
        Check if exporter is started.
        
        Returns:
            True if started, False otherwise
        """
        return self._started
    
    def get_url(self) -> str:
        """
        Get metrics URL.
        
        Returns:
            Metrics URL
        """
        return f"http://{self.host}:{self.port}/metrics"


class PrometheusExporterContext:
    """
    Context manager for PrometheusExporter.
    
    Provides automatic startup and cleanup.
    
    Example:
        >>> registry = MetricsRegistry.get_instance()
        >>> 
        >>> async with PrometheusExporterContext(registry, port=9090):
        ...     # Access metrics at http://localhost:9090/metrics
        ...     pass
    """
    
    def __init__(
        self,
        registry: MetricsRegistry,
        port: int = 9090,
        host: str = "localhost"
    ):
        """
        Initialize context manager.
        
        Args:
            registry: MetricsRegistry instance
            port: HTTP server port
            host: HTTP server host
        """
        self.registry = registry
        self.port = port
        self.host = host
        self.exporter = None
    
    async def __aenter__(self):
        """Enter context manager - start exporter."""
        self.exporter = PrometheusExporter(
            self.registry,
            port=self.port,
            host=self.host
        )
        await self.exporter.start()
        return self.exporter
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager - stop exporter."""
        if self.exporter:
            await self.exporter.stop()
        return False
