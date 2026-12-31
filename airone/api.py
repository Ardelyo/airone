from typing import Optional

from .orchestrator.orchestrator import AirOneConfig, CompressionOrchestrator


class AirOne:
    """
    Main entrypoint for AirOne API.
    """
    def __init__(self, config: Optional[AirOneConfig] = None):
        self.orchestrator = CompressionOrchestrator(config=config)
        
    def compress_file(self, input_path, output_path, progress=None, base=None):
        """
        Compress a file and save as .air. With *base*, the path of an older version,
        only the changes are stored if that is clearly smaller.
        """
        return self.orchestrator.compress_file(input_path, output_path, progress, base)

    def decompress_file(
        self, input_path, output_path, progress=None, base=None, replace_base=True
    ):
        """
        Decompress an .air file back to original. *base* is the older version that the
        file was made with, or a folder that contains it. Unless *replace_base*, it is
        an error if the result would replace that version.
        """
        return self.orchestrator.decompress_file(
            input_path, output_path, progress, base, replace_base
        )
