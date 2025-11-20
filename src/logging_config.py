"""
Logging configuration for the football analysis pipeline.
Provides structured logging with job-specific contexts.
"""

import logging
import logging.handlers
import os
import sys
from datetime import datetime
from typing import Optional
import json


class JobContextFilter(logging.Filter):
    """Filter to add job context to log records"""
    def __init__(self, job_id: Optional[str] = None):
        super().__init__()
        self.job_id = job_id
        
    def filter(self, record):
        record.job_id = self.job_id or "system"
        return True


class JobLogger:
    """Logger wrapper that includes job context"""
    def __init__(self, name: str, job_id: Optional[str] = None):
        self.logger = logging.getLogger(name)
        self.job_id = job_id
        self.filter = JobContextFilter(job_id)
        
        # Add filter to all handlers
        for handler in self.logger.handlers:
            handler.addFilter(self.filter)
            
    def _log_with_tracker(self, level: str, message: str, *args, **kwargs):
        """Log message and also add to job tracker"""
        # Log normally
        getattr(self.logger, level)(message, *args, **kwargs)
        
        # Also add to job tracker if job_id is set
        if self.job_id:
            from .job_tracker import job_tracker
            extra = kwargs.get('extra', {})
            job_tracker.add_log(self.job_id, level.upper(), message % args if args else message, extra)
            
    def debug(self, message: str, *args, **kwargs):
        self._log_with_tracker('debug', message, *args, **kwargs)
        
    def info(self, message: str, *args, **kwargs):
        self._log_with_tracker('info', message, *args, **kwargs)
        
    def warning(self, message: str, *args, **kwargs):
        self._log_with_tracker('warning', message, *args, **kwargs)
        
    def error(self, message: str, *args, **kwargs):
        self._log_with_tracker('error', message, *args, **kwargs)
        
    def critical(self, message: str, *args, **kwargs):
        self._log_with_tracker('critical', message, *args, **kwargs)


class ColoredFormatter(logging.Formatter):
    """Colored formatter for console output"""
    
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        return super().format(record)


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging"""
    
    def format(self, record):
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'job_id': getattr(record, 'job_id', 'system'),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
            
        # Add any extra fields
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'created', 'filename', 'funcName', 
                          'levelname', 'levelno', 'lineno', 'module', 'msecs', 
                          'pathname', 'process', 'processName', 'relativeCreated', 
                          'thread', 'threadName', 'exc_info', 'exc_text', 'stack_info',
                          'job_id', 'getMessage']:
                log_data[key] = value
                
        return json.dumps(log_data)


def setup_logging(log_level: str = "INFO", log_dir: str = "logs", enable_console: bool = True):
    """
    Setup comprehensive logging for the application
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory to store log files
        enable_console: Whether to enable console logging
    """
    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove existing handlers
    root_logger.handlers.clear()
    
    # Console handler with colored output
    if enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_formatter = ColoredFormatter(
            '%(asctime)s - [%(job_id)s] - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        console_handler.addFilter(JobContextFilter())
        root_logger.addHandler(console_handler)
    
    # File handler for all logs (JSON format)
    all_logs_path = os.path.join(log_dir, 'football_analysis.log')
    file_handler = logging.handlers.RotatingFileHandler(
        all_logs_path,
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JSONFormatter())
    file_handler.addFilter(JobContextFilter())
    root_logger.addHandler(file_handler)
    
    # Error file handler (only errors and above)
    error_logs_path = os.path.join(log_dir, 'errors.log')
    error_handler = logging.handlers.RotatingFileHandler(
        error_logs_path,
        maxBytes=10*1024*1024,  # 10MB
        backupCount=5
    )
    error_handler.setLevel(logging.ERROR)
    error_formatter = logging.Formatter(
        '%(asctime)s - [%(job_id)s] - %(name)s - %(levelname)s - %(message)s\n%(exc_info)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    error_handler.setFormatter(error_formatter)
    error_handler.addFilter(JobContextFilter())
    root_logger.addHandler(error_handler)
    
    # Performance log handler
    perf_logger = logging.getLogger('performance')
    perf_handler = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, 'performance.log'),
        maxBytes=10*1024*1024,
        backupCount=3
    )
    perf_handler.setFormatter(JSONFormatter())
    perf_handler.addFilter(JobContextFilter())
    perf_logger.addHandler(perf_handler)
    perf_logger.setLevel(logging.INFO)
    perf_logger.propagate = False
    
    # Set specific logger levels
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('PIL').setLevel(logging.WARNING)
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    
    return root_logger


def get_logger(name: str, job_id: Optional[str] = None) -> JobLogger:
    """
    Get a logger instance with optional job context
    
    Args:
        name: Logger name (usually __name__)
        job_id: Optional job ID for context
        
    Returns:
        JobLogger instance
    """
    return JobLogger(name, job_id)


# Performance logging helpers
def log_performance(logger: JobLogger, operation: str, duration: float, extra: dict = None):
    """Log performance metrics"""
    perf_logger = logging.getLogger('performance')
    perf_data = {
        'operation': operation,
        'duration_seconds': duration,
        'job_id': logger.job_id
    }
    if extra:
        perf_data.update(extra)
    perf_logger.info(f"Performance: {operation}", extra=perf_data)


# Initialize logging when module is imported
if not logging.getLogger().handlers:
    setup_logging()
