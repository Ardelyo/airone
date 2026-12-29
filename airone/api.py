from typing import Optional

from .orchestrator.orchestrator import AirOneConfig, CompressionOrchestrator


class AirOne:
    """
    Main entrypoint for AirOne API.
    """
    def __init__(self, config: Optional[AirOneConfig] = None):
        self.orchestrator = CompressionOrchestrator(config=config)
        
    def compress_file(self, input_path, output_path, progress=None):
        """Compress a file and save as .air"""
        return self.orchestrator.compress_file(input_path, output_path, progress)

    def decompress_file(self, input_path, output_path, progress=None):
        """Decompress an .air file back to original"""
        return self.orchestrator.decompress_file(input_path, output_path, progress)
