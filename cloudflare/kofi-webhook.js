// Ko-fi webhook receiver for XENO
// Verifies the webhook token and logs donations

addEventListener('fetch', event => {
  event.respondWith(handleRequest(event.request));
});

async function handleRequest(request) {
  if (request.method !== 'POST') {
    return new Response('Method not allowed', { status: 405 });
  }

  // Verify webhook token (set via: wrangler secret put KOFI_TOKEN)
  if (typeof KOFI_TOKEN === 'undefined') {
    return new Response('Server misconfigured', { status: 500 });
  }
  const token = request.headers.get('X-KoFi-Verification-Token');
  const expectedToken = KOFI_TOKEN;
  
  if (token !== expectedToken) {
    return new Response('Invalid token', { status: 401 });
  }

  try {
    const data = await request.json();
    
    // Log the event (you can extend this to send emails, Discord notifications, etc.)
    console.log('Ko-fi webhook received:', JSON.stringify(data, null, 2));
    
    // Example: if this is a donation, log it
    if (data.type === 'donation' || data.event_type === 'donation') {
      console.log('Donation received: ' + data.amount + ' ' + data.currency + ' from ' + data.from_name);
    }
    
    return new Response('OK', { status: 200 });
  } catch (error) {
    console.error('Webhook error:', error);
    return new Response('Bad request', { status: 400 });
  }
}